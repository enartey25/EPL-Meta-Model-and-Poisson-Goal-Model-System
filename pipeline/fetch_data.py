"""Data ingestion: match results from football-data.co.uk, match-level xG and
fixture lists from FotMob.

Understat (the original xG source, via ``understatapi``) has been offline
site-wide, so xG now comes from FotMob's public match API. Fetched xG is cached
in ``data/xg_fotmob.csv`` (committed), so a weekly run only requests matches
played since the last run.

Fallback: when FotMob refuses requests (it has returned HTTP 403 since December
2026), fixtures are rebuilt from the committed ``data/matches.csv`` plus the
official Fantasy Premier League API (or football-data.co.uk's upcoming-fixtures
feed if that fails too), cached xG is reused, and matches with no cached xG use
goals as a stand-in. FotMob is tried first on every run,
so the pipeline returns to full data automatically once it is reachable again.
"""
import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from inference_utils import normalize_team_names
from pipeline import config

logger = logging.getLogger(__name__)

XG_CACHE = os.path.join(config.DATA_DIR, "xg_fotmob.csv")
RESULT_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
               "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]
MAX_MISSING_XG_SHARE = 0.02           # with FotMob available
FALLBACK_MAX_MISSING_XG_SHARE = 0.10  # FotMob unreachable: new matches have no xG
MATCHES_CSV = os.path.join(config.DATA_DIR, "matches.csv")
FPL_URL = "https://fantasy.premierleague.com/api"
FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"


def _get(url, params=None, retries=4, as_json=True):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=config.HTTP_HEADERS, timeout=30)
            if r.status_code == 200:
                return r.json() if as_json else r.text
            last = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            last = str(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Request failed after {retries} attempts: {url} {params or ''} ({last})")


# ---------------------------------------------------------------- results
def fetch_results(seasons_start_years) -> pd.DataFrame:
    frames = []
    for y in seasons_start_years:
        season = config.season_label(y)
        text = _get(config.football_data_url(y), as_json=False)
        df = pd.read_csv(io.StringIO(text), encoding="latin-1")
        if df.empty or "FTR" not in df.columns:
            logger.info(f"{season}: no results published yet")
            continue
        df = df[[c for c in RESULT_COLS if c in df.columns]].dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTR"])
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
        df["HomeTeam"] = normalize_team_names(df["HomeTeam"])
        df["AwayTeam"] = normalize_team_names(df["AwayTeam"])
        df["season"] = season
        frames.append(df)
        logger.info(f"{season}: {len(df)} results")
    if not frames:
        raise RuntimeError("No match results could be loaded from football-data.co.uk")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- FotMob
def _find_xg(node):
    """Depth-first search for the first populated 'expected_goals' stat."""
    if isinstance(node, dict):
        if node.get("key") == "expected_goals":
            raw = node.get("rawStats")
            if isinstance(raw, list) and len(raw) == 2 and all(
                    isinstance(v, dict) and v.get("value") is not None for v in raw):
                return float(raw[0]["value"]), float(raw[1]["value"])
        for v in node.values():
            found = _find_xg(v)
            if found:
                return found
    elif isinstance(node, list):
        for v in node:
            found = _find_xg(v)
            if found:
                return found
    return None


def fetch_fotmob_fixtures(seasons_start_years) -> pd.DataFrame:
    """Every fixture (played and scheduled) FotMob lists for the given seasons."""
    rows = []
    for y in seasons_start_years:
        data = _get("https://www.fotmob.com/api/data/leagues",
                    {"id": config.FOTMOB_LEAGUE_ID, "season": config.fotmob_season(y)})
        for m in data["fixtures"]["allMatches"]:
            st = m["status"]
            if st.get("cancelled"):
                continue
            hg = ag = np.nan
            if st.get("finished") and st.get("scoreStr"):
                try:
                    hg, ag = (int(x) for x in st["scoreStr"].replace(" ", "").split("-"))
                except ValueError:
                    pass
            rows.append({"fotmob_id": int(m["id"]), "season": config.season_label(y),
                         "round": m.get("round"), "kickoff_utc": st["utcTime"],
                         "home_team_fotmob": m["home"]["name"], "away_team_fotmob": m["away"]["name"],
                         "finished": bool(st.get("finished")), "fotmob_home_goals": hg,
                         "fotmob_away_goals": ag})
    fx = pd.DataFrame(rows)
    fx["HomeTeam"] = normalize_team_names(fx["home_team_fotmob"])
    fx["AwayTeam"] = normalize_team_names(fx["away_team_fotmob"])
    fx["kickoff_utc"] = pd.to_datetime(fx["kickoff_utc"], utc=True)
    # A fixture can be listed twice (e.g. a postponed match); keep the latest entry
    fx = fx.sort_values("kickoff_utc").drop_duplicates(["season", "HomeTeam", "AwayTeam"], keep="last")
    return fx.reset_index(drop=True)


def update_xg_cache(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Fetch match xG for finished fixtures missing from the cache; return the cache."""
    cache = pd.read_csv(XG_CACHE) if os.path.exists(XG_CACHE) else pd.DataFrame(
        columns=["fotmob_id", "home_xG", "away_xG"])
    have = set(cache["fotmob_id"].astype(int)) if len(cache) else set()
    todo = fixtures[fixtures["finished"] & ~fixtures["fotmob_id"].isin(have)]["fotmob_id"].tolist()
    if todo:
        logger.info(f"Fetching xG for {len(todo)} new matches from FotMob")

        def one(mid):
            d = _get("https://www.fotmob.com/api/data/matchDetails", {"matchId": mid})
            xg = _find_xg(d.get("content", {}).get("stats", {}))
            return {"fotmob_id": mid, "home_xG": xg[0] if xg else np.nan, "away_xG": xg[1] if xg else np.nan}

        with ThreadPoolExecutor(max_workers=6) as pool:
            new = pd.DataFrame(list(pool.map(one, todo)))
        # Don't cache "no xG yet" (FotMob can publish stats a little after full time)
        new = new.dropna(subset=["home_xG", "away_xG"])
        cache = new if cache.empty else pd.concat([cache, new], ignore_index=True)
        os.makedirs(config.DATA_DIR, exist_ok=True)
        cache.sort_values("fotmob_id").to_csv(XG_CACHE, index=False)
    return cache


# ---------------------------------------------------------------- fallback
def _synthetic_id(season, home, away) -> int:
    """Stable negative id for a fixture FotMob never gave us (never clashes with real ids)."""
    import zlib
    return -int(zlib.crc32(f"{season}|{home}|{away}".encode()))


def fetch_fpl_fixtures(current_season: str) -> pd.DataFrame:
    """The current season's fixture list (gameweeks and kick-off times) from the
    official Fantasy Premier League API."""
    names = {t["id"]: t["name"] for t in _get(f"{FPL_URL}/bootstrap-static/")["teams"]}
    fx = pd.DataFrame(_get(f"{FPL_URL}/fixtures/"))
    fx = fx.dropna(subset=["event", "kickoff_time"])  # postponed matches have neither until rescheduled
    kickoff = pd.to_datetime(fx["kickoff_time"], utc=True)
    # Over the summer the API keeps last season's list until the new game opens
    if fx.empty or config.season_label(config.current_season_start(kickoff.min().date())) != current_season:
        raise RuntimeError(f"the API is not serving {current_season} yet")
    return pd.DataFrame({
        "round": fx["event"].astype(float), "kickoff_utc": kickoff,
        "HomeTeam": normalize_team_names(fx["team_h"].map(names)),
        "AwayTeam": normalize_team_names(fx["team_a"].map(names)),
        "finished": fx["finished"].astype(bool) | fx["finished_provisional"].astype(bool)})


def fallback_fixtures(results: pd.DataFrame, current_season: str) -> pd.DataFrame:
    """Fixture table without FotMob: played matches from the committed matches.csv
    (keeping their FotMob ids, rounds and kick-off dates), results newer than that
    file, and upcoming fixtures from the Fantasy Premier League API, or from
    football-data.co.uk if that is unavailable."""
    cols = ["fotmob_id", "season", "round", "kickoff_utc", "HomeTeam", "AwayTeam", "finished"]
    known = pd.read_csv(MATCHES_CSV) if os.path.exists(MATCHES_CSV) else pd.DataFrame(columns=cols)
    known = known.assign(kickoff_utc=pd.to_datetime(known["Date"], utc=True) if len(known) else [], finished=True)
    known = known[cols]

    key = ["season", "HomeTeam", "AwayTeam"]
    new = results.merge(known[key], on=key, how="left", indicator=True)
    new = new[new["_merge"] == "left_only"]
    last_round = known.loc[known["season"] == current_season, "round"].max()
    last_round = 0 if pd.isna(last_round) else int(last_round)
    # Matches added in fallback mode have no round; 10 fixtures make a gameweek
    n_cur = int((known["season"] == current_season).sum() + (new["season"] == current_season).sum())
    last_round = max(last_round, -(-n_cur // 10))
    new_rows = pd.DataFrame({
        "fotmob_id": [_synthetic_id(*k) for k in new[key].itertuples(index=False)],
        "season": new["season"].values, "round": np.nan,
        "kickoff_utc": pd.to_datetime(new["Date"], utc=True).values, "HomeTeam": new["HomeTeam"].values,
        "AwayTeam": new["AwayTeam"].values, "finished": True})

    up_rows = pd.DataFrame(columns=cols)
    try:
        fpl = fetch_fpl_fixtures(current_season)
    except Exception as e:  # fall through to football-data.co.uk
        logger.warning(f"Fantasy Premier League fixtures unavailable ({e}); trying football-data.co.uk")
        fpl = None
    if fpl is not None:
        # Real gameweeks for matches that were added while FotMob was unreachable
        rounds = fpl.set_index(["HomeTeam", "AwayTeam"])["round"].to_dict()
        for played in (known, new_rows):
            gap = played["round"].isna() & (played["season"] == current_season)
            played.loc[gap, "round"] = [rounds.get(k, np.nan) for k in
                                        zip(played.loc[gap, "HomeTeam"], played.loc[gap, "AwayTeam"])]
        up_rows = fpl[~fpl["finished"]].assign(season=current_season)
        up_rows["fotmob_id"] = [_synthetic_id(current_season, h, a)
                                for h, a in zip(up_rows["HomeTeam"], up_rows["AwayTeam"])]
        up_rows = up_rows[cols]
    else:
        try:
            fd = pd.read_csv(io.StringIO(_get(FD_FIXTURES_URL, as_json=False)), encoding="latin-1")
            # The feed starts with a UTF-8 byte-order mark; strip it (and stray spaces) from the headers
            fd.columns = fd.columns.str.replace("^(﻿|ï»¿)", "", regex=True).str.strip()
            divs = sorted(fd["Div"].dropna().unique())
            fd = fd[fd["Div"] == "E0"].copy()
            if fd.empty:
                logger.info(f"football-data.co.uk fixtures feed has no Premier League rows yet (divisions listed: {divs})")
            if len(fd):
                fd["HomeTeam"], fd["AwayTeam"] = normalize_team_names(fd["HomeTeam"]), normalize_team_names(fd["AwayTeam"])
                ko = pd.to_datetime(fd["Date"] + " " + fd["Time"].fillna("15:00"), dayfirst=True)
                fd["kickoff_utc"] = ko.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
                fd = fd.sort_values("kickoff_utc").reset_index(drop=True)
                up_rows = pd.DataFrame({
                    "fotmob_id": [_synthetic_id(current_season, h, a) for h, a in zip(fd["HomeTeam"], fd["AwayTeam"])],
                    "season": current_season,
                    # Approximate gameweek: 10 fixtures per round after the last known one
                    "round": last_round + 1 + np.arange(len(fd)) // 10,
                    "kickoff_utc": fd["kickoff_utc"].values, "HomeTeam": fd["HomeTeam"].values,
                    "AwayTeam": fd["AwayTeam"].values, "finished": False})
        except Exception as e:  # the forecast list is optional; training still works without it
            logger.warning(f"Upcoming fixtures unavailable from football-data.co.uk ({e})")

    fx = pd.concat([known, new_rows, up_rows], ignore_index=True)
    fx["kickoff_utc"] = pd.to_datetime(fx["kickoff_utc"], utc=True)
    fx["finished"] = fx["finished"].astype(bool)
    fx["fotmob_id"] = fx["fotmob_id"].astype("int64")
    fx = fx.sort_values("kickoff_utc").drop_duplicates(key, keep="first")
    logger.warning(f"FotMob fallback: {len(known)} known + {len(new_rows)} new played + "
                   f"{len(up_rows)} upcoming fixtures")
    return fx.reset_index(drop=True)


# ---------------------------------------------------------------- merge
def load_match_data(today=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (played matches with xG, all FotMob fixtures)."""
    years = list(range(config.FIRST_SEASON_START, config.current_season_start(today) + 1))
    results = fetch_results(years)
    current = config.season_label(years[-1])
    try:
        fixtures = fetch_fotmob_fixtures(years)
        fotmob_ok = True
    except RuntimeError as e:
        logger.warning(f"FotMob unavailable ({e}); running in fallback mode")
        fixtures = fallback_fixtures(results, current)
        fotmob_ok = False

    unknown = (set(fixtures["HomeTeam"]) | set(fixtures["AwayTeam"])) - (set(results["HomeTeam"]) | set(results["AwayTeam"]))
    unknown_played = unknown & set(fixtures.loc[fixtures["finished"] & (fixtures["season"] != current), "HomeTeam"])
    if unknown_played:
        raise RuntimeError(f"FotMob team names with no football-data match (add to TEAM_NAME_ALIASES): {sorted(unknown_played)}")

    if fotmob_ok:
        xg = update_xg_cache(fixtures)
    else:
        xg = pd.read_csv(XG_CACHE) if os.path.exists(XG_CACHE) else pd.DataFrame(columns=["fotmob_id", "home_xG", "away_xG"])
    fx = fixtures.merge(xg, on="fotmob_id", how="left")
    df = results.merge(fx[["season", "HomeTeam", "AwayTeam", "fotmob_id", "round", "home_xG", "away_xG"]],
                       on=["season", "HomeTeam", "AwayTeam"], how="left", validate="one_to_one")

    missing = df["home_xG"].isna() | df["away_xG"].isna()
    max_missing = MAX_MISSING_XG_SHARE if fotmob_ok else FALLBACK_MAX_MISSING_XG_SHARE
    if missing.mean() > max_missing:
        raise RuntimeError(f"{missing.sum()} of {len(df)} matches have no xG; refusing to train on a proxy. "
                           f"Examples:\n{df.loc[missing, ['Date', 'HomeTeam', 'AwayTeam']].head(10)}")
    if missing.any():
        # A handful of very recent matches can lack published xG; goals are the stand-in
        logger.warning(f"{missing.sum()} matches without xG; using goals as their xG")
        df.loc[missing, "home_xG"] = df.loc[missing, "FTHG"].astype(float)
        df.loc[missing, "away_xG"] = df.loc[missing, "FTAG"].astype(float)
    df["xg_is_proxy"] = missing

    df["FTR"] = df["FTR"].map({"H": 2, "A": 1, "D": 0})
    if df["FTR"].isna().any():
        raise RuntimeError("Unexpected FTR values in results")
    df["FTR"] = df["FTR"].astype(int)
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} played matches ({df['season'].nunique()} seasons) with xG")
    return df, fixtures
