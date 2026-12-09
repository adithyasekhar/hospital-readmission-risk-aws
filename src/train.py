"""Train and evaluate 30-day readmission models.

Runs unchanged on a laptop or as an Amazon SageMaker training job: SageMaker sets
SM_CHANNEL_TRAIN / SM_MODEL_DIR / SM_OUTPUT_DATA_DIR, which become the defaults here.

    python src/train.py --data-dir ../data --model-dir model --output-dir reports
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from features import CATEGORICAL, GROUP, NUMERIC, SENSITIVE, TARGET, clean, top_specialties  # noqa: E402

SEED = 42


def preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def group_split(df: pd.DataFrame, test_size: float, seed: int = SEED):
    """Split by patient so no patient appears in both sets (prevents leakage)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a, b = next(gss.split(df, groups=df[GROUP]))
    return df.iloc[a], df.iloc[b]


def capacity_table(y: np.ndarray, p: np.ndarray, fractions=(0.05, 0.10, 0.20, 0.30)) -> list[dict]:
    """If a care team can follow up with the top-k% riskiest patients, what do they catch?"""
    order = np.argsort(-p)
    rows = []
    for f in fractions:
        k = int(round(f * len(y)))
        hit = y[order[:k]].sum()
        rows.append({
            "outreach_pct": int(f * 100),
            "patients_contacted": k,
            "readmissions_caught": int(hit),
            "recall": round(hit / y.sum(), 4),
            "precision": round(hit / k, 4),
            "lift_vs_random": round((hit / k) / y.mean(), 2),
            "threshold": round(float(p[order[k - 1]]), 4),
        })
    return rows


def metrics(y, p) -> dict:
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "../../data/uci"))
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    ap.add_argument("--output-dir", default=os.environ.get("SM_OUTPUT_DATA_DIR", "reports"))
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()

    raw = pd.read_csv(Path(args.data_dir) / "diabetic_data.csv", low_memory=False)
    raw_train, raw_test = group_split(raw, 0.2)
    specialties = top_specialties(raw_train)  # vocab learned on training patients only
    train, test = clean(raw_train, specialties), clean(raw_test, specialties)
    fit, val = group_split(train, 0.15)
    print(f"encounters train={len(train):,} test={len(test):,} | "
          f"patients train={train[GROUP].nunique():,} test={test[GROUP].nunique():,} | "
          f"readmit rate={train[TARGET].mean():.3f}")

    # 1) Baseline: regularised logistic regression
    lr = Pipeline([("pre", preprocessor(scale=True)),
                   ("clf", LogisticRegression(C=0.5, max_iter=3000))])
    lr.fit(train, train[TARGET])
    p_lr = lr.predict_proba(test)[:, 1]

    # 2) Gradient boosting with early stopping on a patient-held-out validation split
    pre = preprocessor(scale=False).fit(fit)
    xgb_params = dict(learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8,
                      colsample_bytree=0.7, reg_lambda=2.0, n_jobs=args.n_jobs, random_state=SEED)
    probe = XGBClassifier(n_estimators=3000, eval_metric="aucpr", early_stopping_rounds=150, **xgb_params)
    probe.fit(pre.transform(fit), fit[TARGET], eval_set=[(pre.transform(val), val[TARGET])], verbose=False)
    best_n = probe.best_iteration + 1
    xgb = Pipeline([("pre", preprocessor(scale=False)),
                    ("clf", XGBClassifier(n_estimators=best_n, **xgb_params))])
    xgb.fit(train, train[TARGET])
    p_xgb = xgb.predict_proba(test)[:, 1]

    y = test[TARGET].to_numpy()
    results = {
        "data": {"train_encounters": len(train), "test_encounters": len(test),
                 "train_patients": int(train[GROUP].nunique()), "test_patients": int(test[GROUP].nunique()),
                 "positive_rate_test": round(float(y.mean()), 4)},
        "logistic_regression": metrics(y, p_lr),
        "xgboost": {**metrics(y, p_xgb), "n_estimators": best_n},
        "capacity_xgboost": capacity_table(y, p_xgb),
        "capacity_logreg": capacity_table(y, p_lr),
    }
    print(json.dumps(results, indent=2))

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    cap = {r["outreach_pct"]: r["threshold"] for r in results["capacity_xgboost"]}
    joblib.dump({"pipeline": xgb, "specialties": specialties, "numeric": NUMERIC,
                 "categorical": CATEGORICAL,
                 # risk tiers sized to care-team capacity: top 10% = high, next 20% = medium
                 "thresholds": {"high": cap[10], "medium": cap[30]}},
                Path(args.model_dir) / "model.joblib")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    preds = test[[GROUP, TARGET, *SENSITIVE]].assign(p_xgb=p_xgb, p_lr=p_lr)
    preds.to_csv(out / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
