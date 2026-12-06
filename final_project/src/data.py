"""Build the master table for the Seoul bike final project.

Order matters (see the plan, section 2.1):
1. parse Date + Hour into one hourly timestamp and sort;
2. build demand lags and previous-hour weather on the FULL timeline
   (non-functioning hours kept), so shift(24) really means 24 hours earlier;
3. mark eligible rows: target hour functioning AND all three lags exist;
4. label train / val / test by target time.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # final_project/
CSV = ROOT.parent / "midterm_project" / "csv_data" / "SeoulBike.csv"
MASTER = ROOT / "data" / "master.csv"

EXPECTED_SHA256 = "373339b71a8935d69e9af0abf26a70744632119862eeb3919efb389a7b749c60"
EXPECTED_COUNTS = {"raw": 8760, "eligible": 8297, "train": 4152, "val": 720, "test": 3425}

TRAIN_START = pd.Timestamp("2017-12-08")
VAL_START = pd.Timestamp("2018-06-01")
TEST_START = pd.Timestamp("2018-07-01")
TEST_MONTHS = [7, 8, 9, 10, 11]

# raw CSV column order -> short names (the degree sign is mis-encoded in the file)
RAW_NAMES = ["Date", "y", "Hour", "temp", "humidity", "wind", "visibility", "dew",
             "solar", "rain", "snow", "Seasons", "Holiday", "Functioning"]
WEATHER = ["temp", "humidity", "wind", "rain", "snow"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_variants(path):
    """SHA-256 of the file as stored and with LF / CRLF line endings.

    Git may check text files out with CRLF on Windows and LF on macOS/Linux,
    so a hash recorded on one OS is matched against both line-ending forms.
    """
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def build_master():
    raw = pd.read_csv(CSV, encoding="latin-1")
    raw.columns = RAW_NAMES
    df = raw.copy()
    df["timestamp"] = (pd.to_datetime(df["Date"], format="%d/%m/%Y")
                       + pd.to_timedelta(df["Hour"], unit="h"))
    df = df.sort_values("timestamp").reset_index(drop=True)

    # the timeline must be a gap-free hourly grid, otherwise shift(k) != k hours
    step = df["timestamp"].diff().dropna()
    assert (step == pd.Timedelta("1h")).all(), "timeline has gaps or duplicates"

    # --- H: demand lags, built BEFORE dropping non-functioning hours
    for k in (1, 24, 168):
        df[f"lag_{k}"] = df["y"].shift(k)

    # --- W: weather. E2 uses the last completed hour (shift 1); E3 the target hour
    for w in WEATHER:
        df[f"{w}_prev"] = df[w].shift(1)
        df[f"{w}_now"] = df[w]

    # --- T: target-hour cycle (Monday = 0)
    df["weekday"] = df["timestamp"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

    # --- C: holiday one-hot (both columns kept); seasons one-hot only for the X4 add-back
    df["holiday_yes"] = (df["Holiday"] == "Holiday").astype(int)
    df["holiday_no"] = (df["Holiday"] == "No Holiday").astype(int)
    for s in ["Winter", "Spring", "Summer", "Autumn"]:
        df[f"season_{s.lower()}"] = (df["Seasons"] == s).astype(int)

    # --- eligibility and split (by target time)
    lags_ok = df[["lag_1", "lag_24", "lag_168"]].notna().all(axis=1)
    df["eligible"] = (df["Functioning"] == "Yes") & lags_ok
    ts = df["timestamp"]
    df["split"] = np.select(
        [ts < TRAIN_START, ts < VAL_START, ts < TEST_START],
        ["warmup", "train", "val"], default="test")
    df["month"] = ts.dt.month
    return df


def check_counts(df):
    counts = {
        "raw": len(df),
        "eligible": int(df["eligible"].sum()),
        "train": int((df["eligible"] & (df["split"] == "train")).sum()),
        "val": int((df["eligible"] & (df["split"] == "val")).sum()),
        "test": int((df["eligible"] & (df["split"] == "test")).sum()),
    }
    assert counts == EXPECTED_COUNTS, f"count mismatch: {counts}"
    assert int((df["eligible"] & (df["split"] == "warmup")).sum()) == 0
    return counts


def load_master():
    """Read master.csv (build it first if missing) and re-check the counts."""
    if not MASTER.exists():
        MASTER.parent.mkdir(parents=True, exist_ok=True)
        build_master().to_csv(MASTER, index=False)
    df = pd.read_csv(MASTER, parse_dates=["timestamp"])
    check_counts(df)
    return df


if __name__ == "__main__":
    h = sha256(CSV)
    assert EXPECTED_SHA256 in sha256_variants(CSV), f"CSV content changed: {h}"
    df = build_master()
    counts = check_counts(df)
    MASTER.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MASTER, index=False)
    print("CSV sha256:", h)
    print("counts:", counts)
    print("wrote", MASTER)
