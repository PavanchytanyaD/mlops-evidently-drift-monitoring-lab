"""Monthly monitoring with Evidently: compare each month of 1998 with the reference
period (the last part of 1997), check data drift and model quality, and decide
whether the model is fine, needs watching, or should be retrained."""
import argparse
import json
import os

import joblib
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import Accuracy, F1Score, RocAuc
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.tests import gte

from data import FEATURES, ROOT, TARGET, load, monthly_batches, reference_split
from train import MODEL_DIR, train_model

REPORT_DIR = ROOT / "reports"
MIN_ROC_AUC = 0.75        # the model scores 0.80 on the reference period
MAX_DRIFT_SHARE = 0.5     # Evidently's default: warn when half the columns drifted

SCHEMA = DataDefinition(
    numerical_columns=FEATURES + ["prediction"],
    classification=[BinaryClassification(target=TARGET, prediction_probas="prediction")],
)


def with_predictions(model, df):
    out = df[FEATURES + [TARGET]].copy()
    out["prediction"] = model.predict_proba(df[FEATURES])[:, 1]
    return out


def column_drift(result):
    """(column, score, threshold, drifted) for every ValueDrift metric in the report.

    Evidently picks the test by sample size. For numeric columns with more than 1,000
    rows it uses the normed Wasserstein distance (drift when the distance is at least
    the threshold); for smaller samples it uses the K-S test, whose score is a p-value
    (drift when the p-value is below the threshold)."""
    out = []
    for m in result["metrics"]:
        name = m["metric_name"]
        if name.startswith("ValueDrift("):
            params = dict(part.split("=", 1) for part in name[len("ValueDrift("):-1].split(","))
            score, threshold = float(m["value"]), float(params["threshold"])
            is_p_value = "p_value" in params["method"]
            drifted = score < threshold if is_p_value else score >= threshold
            out.append((params["column"], score, threshold, drifted))
    return out


def check_month(model, reference, current):
    """Runs the Evidently report for one month and returns the snapshot and a summary row."""
    report = Report([
        DataDriftPreset(columns=FEATURES),
        RocAuc(tests=[gte(MIN_ROC_AUC)]),
        Accuracy(),
        F1Score(),
        DataSummaryPreset(),
    ])
    snapshot = report.run(
        Dataset.from_pandas(with_predictions(model, current), data_definition=SCHEMA),
        Dataset.from_pandas(with_predictions(model, reference), data_definition=SCHEMA),
    )
    result = snapshot.dict()
    values = {m["metric_name"].split("(")[0]: m["value"] for m in result["metrics"]}
    drifted = sorted(column for column, _, _, has_drifted in column_drift(result) if has_drifted)
    drift_share = values["DriftedColumnsCount"]["share"]
    roc_auc = values["RocAuc"]
    if roc_auc < MIN_ROC_AUC:
        decision = "retrain"
    elif drift_share >= MAX_DRIFT_SHARE:
        decision = "drift warning"
    else:
        decision = "ok"

    row = {
        "rows": len(current),
        "up_rate": round(float(current[TARGET].mean()), 3),
        "drifted_columns": len(drifted),
        "drift_share": round(drift_share, 3),
        "drifted": ", ".join(drifted),
        "roc_auc": round(roc_auc, 3),
        "accuracy": round(values["Accuracy"], 3),
        "f1": round(values["F1Score"], 3),
        "decision": decision,
    }
    return snapshot, row


def run(retrain=False, save_html=False):
    """Checks every month of 1998. With retrain=True, a month that ends in 'retrain'
    triggers a new model trained on everything seen so far (from May 1997 to the end
    of that month), which is used from the next month on."""
    df = load()
    train, reference = reference_split(df)
    model = joblib.load(MODEL_DIR / "model.joblib") if (MODEL_DIR / "model.joblib").exists() else train_model(train)
    version = 1

    rows = []
    for month, current in monthly_batches(df):
        snapshot, row = check_month(model, reference, current)
        row = {"month": month, "model_version": f"v{version}", **row}
        rows.append(row)
        if save_html:
            (REPORT_DIR / "html").mkdir(parents=True, exist_ok=True)
            snapshot.save_html(str(REPORT_DIR / "html" / f"{month}.html"))

        if retrain and row["decision"] == "retrain":
            seen = df[df["timestamp"] <= current["timestamp"].max()]
            cut = int(len(seen) * 0.9)
            # the newest 10% becomes the reference for the following months
            model, reference = train_model(seen.iloc[:cut]), seen.iloc[cut:]
            version += 1
    return pd.DataFrame(rows)


def markdown_table(df):
    cols = ["month", "model_version", "drifted_columns", "drift_share", "roc_auc", "decision"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", action="store_true", help="save one Evidently HTML report per month")
    args = parser.parse_args()

    REPORT_DIR.mkdir(exist_ok=True)
    static = run(retrain=False, save_html=args.html)
    retrained = run(retrain=True)
    static.to_csv(REPORT_DIR / "monitoring_static_model.csv", index=False)
    retrained.to_csv(REPORT_DIR / "monitoring_with_retraining.csv", index=False)

    print("Model trained on 1997 data, never retrained:")
    print(static.drop(columns=["drifted"]).to_string(index=False))
    print("\nSame checks, retraining when a month says 'retrain':")
    print(retrained[["month", "model_version", "drift_share", "roc_auc", "decision"]].to_string(index=False))
    summary = {
        "static_mean_roc_auc": round(float(static.roc_auc.mean()), 3),
        "retrained_mean_roc_auc": round(float(retrained.roc_auc.mean()), 3),
        "static_months_below_min": int((static.roc_auc < MIN_ROC_AUC).sum()),
        "retrained_months_below_min": int((retrained.roc_auc < MIN_ROC_AUC).sum()),
        "retrains": int(retrained.model_version.nunique() - 1),
    }
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))

    # Show both tables on the GitHub Actions run page
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("## Model trained on 1997, never retrained\n\n" + markdown_table(static) + "\n\n")
            f.write("## Retraining when a month says retrain\n\n" + markdown_table(retrained) + "\n")
