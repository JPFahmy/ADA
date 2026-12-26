"""Shared paths, constants and small functions for the ADA notebooks.

Code written with the help of Claude Code. Analysis choices and review by the author.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

# --- Paths (all relative to the repository root, never absolute) -------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"        # the downloaded Zenodo zip
CLEAN_DIR = DATA_DIR / "clean"    # the files we keep from it
FIG_DIR = ROOT / "figures"
RESULTS_DIR = FIG_DIR / "results"  # result tables (CSV, full precision), written by 02-03d
PAPER_DIR = FIG_DIR / "paper"      # the paper's tables (.tex) and figures (.pdf), written by 03c and 04

# --- Reproducibility ---------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Fix the global NumPy seed and return a seeded Generator."""
    np.random.seed(seed)
    return np.random.default_rng(seed)


# --- Data source: Open Play v1.3.0 on Zenodo ---------------------------------
ZENODO_RECORD = "23419571"
ZENODO_DOI = "10.5281/zenodo.23419571"
ZIP_NAME = "open-play-v1.3.0.zip"
ZIP_URL = (
    f"https://zenodo.org/api/records/{ZENODO_RECORD}"
    f"/files/digital-wellbeing/{ZIP_NAME}/content"
)
ZIP_MD5 = "ef070240cf14f1b85179c52947864afe"  # published by Zenodo

# Files we keep from data/clean/ inside the zip.
CLEAN_FILES = [
    "simon", "steam", "xbox", "nintendo", "ios", "android",
    "game_metadata", "survey_intake",
]

# Main date/time column of each file (used for date ranges and time windows).
DATE_COLS = {
    "simon": "datetime",                     # UTC timestamp of the test
    "steam": "approximate_session_start",    # UTC
    "xbox": "session_start",                 # UTC
    "nintendo": "session_start",             # UTC
    "ios": "day_local",                      # local calendar date (daily total)
    "android": "day_local",                  # local calendar date (daily total)
    "game_metadata": "release_date",         # game release, not a person
    "survey_intake": "date",                 # UTC timestamp of intake survey
}

PLATFORMS = ["steam", "xbox", "nintendo", "ios", "android"]


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_clean(name: str) -> pd.DataFrame:
    """Read data/clean/<name>.csv.gz and parse its main date column."""
    df = pd.read_csv(CLEAN_DIR / f"{name}.csv.gz", low_memory=False)
    col = DATE_COLS.get(name)
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=(col != "day_local"))
    return df


def profile(df: pd.DataFrame, name: str) -> dict:
    """One summary row: rows, unique pid, date range, missing cells."""
    col = DATE_COLS.get(name)
    d = df[col] if col in df.columns else pd.Series(dtype="datetime64[ns]")
    return {
        "file": name,
        "rows": len(df),
        "columns": df.shape[1],
        "unique_pid": df["pid"].nunique() if "pid" in df.columns else np.nan,
        "date_col": col,
        "date_min": d.min(),
        "date_max": d.max(),
        "unparsed_dates": int(d.isna().sum()) if len(d) else np.nan,
        "cols_with_missing": int((df.isna().sum() > 0).sum()),
        "missing_cells": int(df.isna().sum().sum()),
    }


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and share for every column that has any missing values."""
    n = df.isna().sum()
    n = n[n > 0].sort_values(ascending=False)
    return pd.DataFrame({"missing": n, "share": (n / len(df)).round(3)})


def has_record_in_window(tests: pd.DataFrame, records: pd.DataFrame,
                         test_time: str, record_time: str,
                         window: pd.Timedelta) -> pd.Series:
    """For each test, True if the same pid has a record in [t - window, t).

    Uses merge_asof: find each test's latest earlier record (strictly before
    the test) and check that it is no more than `window` older than the test.
    Returns a boolean Series aligned to `tests.index`.
    """
    left = (tests[["pid", test_time]].dropna().reset_index()
            .sort_values(test_time))
    right = (records[["pid", record_time]].dropna()
             .rename(columns={record_time: "_rec"}).sort_values("_rec"))
    m = pd.merge_asof(left, right, left_on=test_time, right_on="_rec",
                      by="pid", direction="backward",
                      allow_exact_matches=False, tolerance=window)
    return m.set_index("index")["_rec"].notna().reindex(tests.index, fill_value=False)


def clip_sessions(tests: pd.DataFrame, sessions: pd.DataFrame,
                  window: pd.Timedelta, test_time: str = "datetime") -> pd.DataFrame:
    """Sessions overlapping [t - window, t) for each test, clipped to the window.

    `sessions` has columns pid, start, end (UTC timestamps) and any others (kept).
    Returns one row per (test, session) with `test` (the index of `tests`), `t`,
    the clipped interval `s`-`e` and its length in `minutes`.
    """
    t = tests[["pid", test_time]].reset_index(names="test").rename(columns={test_time: "t"})
    m = t.merge(sessions, on="pid")
    lo = m["t"] - window
    keep = (m["start"] < m["t"]) & (m["end"] > lo)
    m, lo = m[keep].copy(), lo[keep]
    m["s"] = m["start"].where(m["start"] > lo, lo)      # clip at the start of the window
    m["e"] = m["end"].where(m["end"] < m["t"], m["t"])   # clip at the test time
    m["minutes"] = (m["e"] - m["s"]).dt.total_seconds() / 60
    return m


def window_minutes(tests: pd.DataFrame, sessions: pd.DataFrame,
                   window: pd.Timedelta, test_time: str = "datetime") -> pd.DataFrame:
    """Minutes of play in [t - window, t) for each test and platform.

    `sessions` has columns pid, platform, start, end (UTC timestamps).
    Each session is clipped to the window (a session that started earlier counts
    only from t - window; one still running at t counts only up to t).
    Overlapping sessions of the same platform are merged, so no minute is counted twice.

    Returns one row per (test, platform) that has play in the window, with
    `raw` (clipped, not merged) and `merged` minutes. `test` is the index of `tests`.
    """
    m = clip_sessions(tests, sessions, window, test_time)

    # Merge overlapping intervals: a new block starts when a session begins after
    # the latest end seen so far within the same test and platform.
    keys = ["test", "platform"]
    m = m.sort_values(keys + ["s"])
    run_end = m.groupby(keys)["e"].cummax()
    prev_end = run_end.groupby([m["test"], m["platform"]]).shift()
    m["block"] = (prev_end.isna() | (m["s"] > prev_end)).cumsum()
    blocks = m.groupby(keys + ["block"]).agg(s=("s", "min"), e=("e", "max"))
    blocks["merged"] = (blocks["e"] - blocks["s"]).dt.total_seconds() / 60

    out = m.groupby(keys)["minutes"].sum().rename("raw").to_frame()
    out["merged"] = blocks.groupby(level=keys)["merged"].sum()
    return out.reset_index()


# --- Model data, shared by the model notebooks (03_model, 03b, 03c, 03d) -------------------------
OUTCOME = "score_final"
NUMERIC_CONTROLS = ["age", "edu_level"]
# categorical controls and their reference level (left out of the 0/1 columns)
CATEGORICAL_CONTROLS = {"gender": "Man", "adhd": "no", "country": "US", "wave": "1", "device_type": "Mobile"}
PLAY = ["play_log", "zero_play"]
GENRE_SHARES = ["share_shooter", "share_rpg", "share_strategy", "share_simulation",
                "share_sport_racing", "share_puzzle_card", "share_genre_unknown"]   # reference: action_adventure


def load_model_data() -> pd.DataFrame:
    """Tests with `in_model` from analysis.csv.gz, plus play_log = log(1 + hours) and zero_play (0/1)."""
    df = pd.read_csv(CLEAN_DIR / "analysis.csv.gz")
    df = df[df["in_model"]].reset_index(drop=True)
    assert (len(df), df["pid"].nunique()) == (2763, 1344)
    assert df["play_min"].notna().all()
    df["play_log"] = np.log1p(df["play_min"] / 60)
    df["zero_play"] = (df["play_status"] == "zero").astype(int)
    return df


def design(data: pd.DataFrame) -> pd.DataFrame:
    """Predictor matrix: numeric controls, 0/1 columns for categories (reference left out), play, genres."""
    X = data[NUMERIC_CONTROLS].astype(float)
    for col, ref in CATEGORICAL_CONTROLS.items():
        dummies = pd.get_dummies(data[col].astype(str), prefix=col, dtype=float)
        X = X.join(dummies.drop(columns=f"{col}_{ref}"))
    return X.join(data[PLAY + GENRE_SHARES].astype(float))


def stars(p: float) -> str:
    """Significance marks: *** p < 0.001, ** p < 0.01, * p < 0.05."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# --- Habitual play and shared OLS, used by 03b, 03c and 03d ----------------------------------
# log(1 + hours per week) column -> hours-per-week column of habitual.csv.gz (built in 02_clean, step 9)
HAB_COLS = {"hab_log": "hab_hours_week", "shooter_log": "hab_shooter_hours_week", "other_log": "hab_other_hours_week"}
LINKED = ["steam_linked", "xbox_linked", "nintendo_linked"]


def control_columns(data: pd.DataFrame) -> list:
    """Names of the control columns of design(): numeric controls and 0/1 category columns."""
    return [c for c in design(data).columns if c not in PLAY + GENRE_SHARES]


def with_controls(data: pd.DataFrame) -> pd.DataFrame:
    """`data` plus the control columns of design(), prefixed with x_ (the same controls as in 03_model)."""
    return data.join(design(data)[control_columns(data)].add_prefix("x_"))


def load_habitual_tests() -> pd.DataFrame:
    """Tests with `in_model` (load_model_data), joined with habitual.csv.gz (one row per person), with the
    log(1 + hours per week) columns, whole tracked period and before the first test (_pre), and the x_ controls."""
    df = load_model_data()
    hab = pd.read_csv(CLEAN_DIR / "habitual.csv.gz")
    assert hab["pid"].is_unique
    hd = df.merge(hab, on="pid", how="left", validate="many_to_one")
    for new, col in HAB_COLS.items():
        hd[new] = np.log1p(hd[col])
        hd[new + "_pre"] = np.log1p(hd[col + "_pre"])
    return with_controls(hd)


def fit_ols(data: pd.DataFrame, outcome: str, terms: list, controls: list):
    """OLS of `outcome` on `terms` + `controls`, standard errors clustered by pid."""
    import statsmodels.api as sm
    X = sm.add_constant(data[terms + controls].astype(float))
    return sm.OLS(data[outcome].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": data["pid"]})
