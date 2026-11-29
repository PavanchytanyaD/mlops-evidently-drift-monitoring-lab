import pandas as pd

import data


def test_every_row_is_30_minutes_after_the_last():
    raw = pd.read_csv(data.DATA_PATH, parse_dates=["timestamp"])
    assert raw["timestamp"].diff().dropna().eq(pd.Timedelta("30min")).all()
    assert len(raw) == 45312


def test_victoria_columns_are_filler_before_may_1997():
    raw = pd.read_csv(data.DATA_PATH, parse_dates=["timestamp"])
    before = raw[raw["timestamp"] < data.VICTORIA_DATA_START]
    assert before[["vicdemand", "transfer"]].nunique().eq(1).all()
    assert data.load()["timestamp"].min() == pd.Timestamp(data.VICTORIA_DATA_START)


def test_reference_split_is_in_time_order_and_before_1998():
    train, reference = data.reference_split(data.load())
    assert train["timestamp"].max() < reference["timestamp"].min()
    assert reference["timestamp"].max() < pd.Timestamp(data.REFERENCE_END)
    assert len(train) / (len(train) + len(reference)) > 0.79


def test_monthly_batches_cover_1998():
    batches = data.monthly_batches(data.load())
    assert [month for month, _ in batches] == [f"1998-{m:02d}" for m in range(1, 13)]
    assert all(set(batch[data.TARGET].unique()) == {0, 1} for _, batch in batches)
