"""Download the Elec2 electricity data from OpenML once and save it with real timestamps.

The file has one row every 30 minutes from 7 May 1996, in time order, with the date
normalised to 0-1. The row number gives back the real date and time.
"""
import io
import urllib.request

import numpy as np
import pandas as pd

from data import DATA_PATH

URL = "https://www.openml.org/data/download/2419/electricity-normalized.arff"
START = pd.Timestamp("1996-05-07")


def read_arff(text):
    lines = text.splitlines()
    columns = [line.split()[1] for line in lines if line.lower().startswith("@attribute")]
    start = next(i for i, line in enumerate(lines) if line.lower().startswith("@data"))
    return pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=columns)


if __name__ == "__main__":
    df = read_arff(urllib.request.urlopen(URL).read().decode())
    row = np.arange(len(df))
    df.insert(0, "timestamp", START + pd.to_timedelta(row // 48, "D") + pd.to_timedelta(row % 48 * 30, "min"))
    df["up"] = (df["class"] == "UP").astype(int)
    df = df.drop(columns=["date", "class"])
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"{len(df)} rows from {df.timestamp.min()} to {df.timestamp.max()} -> {DATA_PATH}")
