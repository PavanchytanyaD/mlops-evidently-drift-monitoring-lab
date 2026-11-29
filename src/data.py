from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "electricity.csv"

FEATURES = ["day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
TARGET = "up"

# Victoria's price, demand and transfer were not recorded before this date; the dataset
# fills them with a constant, so the lab only uses the rows after it
VICTORIA_DATA_START = "1997-05-05"
REFERENCE_END = "1998-01-01"   # reference period: 5 May 1997 to 31 Dec 1997
TRAIN_SHARE = 0.8              # first 80% of the reference period trains the model


def load(path=None):
    df = pd.read_csv(path or DATA_PATH, parse_dates=["timestamp"])
    return df[df["timestamp"] >= VICTORIA_DATA_START].reset_index(drop=True)


def reference_split(df):
    """Train rows and reference rows, both from the reference period, in time order."""
    ref = df[df["timestamp"] < REFERENCE_END]
    cut = int(len(ref) * TRAIN_SHARE)
    return ref.iloc[:cut], ref.iloc[cut:]


def monthly_batches(df):
    """The production data after the reference period, one table per calendar month."""
    current = df[df["timestamp"] >= REFERENCE_END]
    return [(str(month), batch) for month, batch in current.groupby(current["timestamp"].dt.to_period("M"))]
