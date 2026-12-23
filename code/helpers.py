"""Shared paths, constants and small functions for the ADA notebooks.

Written with Claude Code (Claude Opus 5.5); reviewed by the project author.
See AI_LOG.md.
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
