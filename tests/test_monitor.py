import numpy as np
import pandas as pd
import pytest

import monitor
from data import FEATURES, TARGET, load, reference_split


class Fixed:
    """Stand-in model that returns given probabilities."""
    def __init__(self, proba):
        self.proba = proba

    def predict_proba(self, X):
        p = self.proba(X)
        return np.column_stack([1 - p, p])


def frame(rng, n, shift=0.0):
    df = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES})
    df["nswprice"] += shift
    df[TARGET] = rng.integers(0, 2, n)
    return df


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


def test_good_model_and_same_data_is_ok(rng):
    ref = frame(rng, 800)
    # a model that knows the answer: probability 0.9 for UP, 0.1 for DOWN
    good = Fixed(lambda X: np.where(ref[TARGET].to_numpy()[: len(X)] == 1, 0.9, 0.1))
    _, row = monitor.check_month(good, ref, ref)
    assert row["decision"] == "ok"
    assert row["drifted_columns"] == 0 and row["roc_auc"] == 1.0


def test_shifted_column_is_reported_as_drifted(rng):
    ref, cur = frame(rng, 800), frame(rng, 800, shift=3.0)
    _, row = monitor.check_month(Fixed(lambda X: np.full(len(X), 0.5)), ref, cur)
    assert "nswprice" in row["drifted"].split(", ")


def test_weak_model_means_retrain(rng):
    ref, cur = frame(rng, 800), frame(rng, 800)
    _, row = monitor.check_month(Fixed(lambda X: np.full(len(X), 0.5)), ref, cur)
    assert row["roc_auc"] == 0.5
    assert row["decision"] == "retrain"


def test_column_drift_reads_distances_and_p_values():
    result = {"metrics": [
        {"metric_name": "ValueDrift(column=transfer,method=Wasserstein distance (normed),threshold=0.1)", "value": 0.6},
        {"metric_name": "ValueDrift(column=day,method=Wasserstein distance (normed),threshold=0.1)", "value": 0.02},
        {"metric_name": "ValueDrift(column=nswprice,method=K-S p_value,threshold=0.05)", "value": 0.001},
        {"metric_name": "ValueDrift(column=period,method=K-S p_value,threshold=0.05)", "value": 0.8},
        {"metric_name": "RocAuc(classification_name=default)", "value": 0.8},
    ]}
    assert [(c, drifted) for c, _, _, drifted in monitor.column_drift(result)] == [
        ("transfer", True), ("day", False), ("nswprice", True), ("period", False)]


def test_drifted_columns_match_evidently_share(runs):
    static, _ = runs
    assert (static["drifted_columns"] / len(FEATURES)).round(3).equals(static["drift_share"])


@pytest.fixture(scope="module")
def runs():
    return monitor.run(retrain=False), monitor.run(retrain=True)


def test_reference_model_is_good_on_reference_period():
    train, reference = reference_split(load())
    model = monitor.train_model(train)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(reference[TARGET], model.predict_proba(reference[FEATURES])[:, 1]) > 0.75


def test_monitoring_runs_every_month(runs):
    static, retrained = runs
    assert len(static) == len(retrained) == 12
    assert static["model_version"].eq("v1").all()
    assert set(static["decision"]) <= {"ok", "drift warning", "retrain"}


def test_january_1998_needs_retraining(runs):
    static, _ = runs
    jan = static.iloc[0]
    assert jan["month"] == "1998-01" and jan["decision"] == "retrain"


def test_retraining_uses_new_versions_after_retrain_months(runs):
    _, retrained = runs
    versions = retrained["model_version"].tolist()
    for i, row in retrained.iloc[:-1].iterrows():
        bumped = versions[i + 1] != versions[i]
        assert bumped == (row["decision"] == "retrain")
