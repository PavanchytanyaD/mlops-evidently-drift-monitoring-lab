import json

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data import FEATURES, ROOT, TARGET, load, reference_split

MODEL_DIR = ROOT / "model"


def train_model(df):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                           early_stopping=True, random_state=42)
    return model.fit(df[FEATURES], df[TARGET])


if __name__ == "__main__":
    train, reference = reference_split(load())
    model = train_model(train)
    auc = roc_auc_score(reference[TARGET], model.predict_proba(reference[FEATURES])[:, 1])

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    info = {
        "train_rows": len(train),
        "train_period": [str(train.timestamp.min()), str(train.timestamp.max())],
        "reference_rows": len(reference),
        "reference_period": [str(reference.timestamp.min()), str(reference.timestamp.max())],
        "reference_roc_auc": round(float(auc), 4),
    }
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
