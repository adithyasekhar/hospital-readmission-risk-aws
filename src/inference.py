"""Amazon SageMaker inference handlers (scikit-learn serving container).

Request:  {"instances": [ {raw UCI-style encounter fields...}, ... ]}
Response: {"predictions": [ {"readmission_risk": 0.23, "risk_tier": "high"}, ... ]}
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import clean  # noqa: E402


def model_fn(model_dir: str):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type: str = "application/json") -> pd.DataFrame:
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(body)
    records = payload["instances"] if isinstance(payload, dict) else payload
    return pd.DataFrame(records)


def predict_fn(df: pd.DataFrame, bundle) -> list[dict]:
    X = clean(df, bundle["specialties"], filter_rows=False)
    p = bundle["pipeline"].predict_proba(X)[:, 1]
    t = bundle["thresholds"]
    tier = lambda v: "high" if v >= t["high"] else ("medium" if v >= t["medium"] else "low")  # noqa: E731
    return [{"readmission_risk": round(float(v), 4), "risk_tier": tier(v)} for v in p]


def output_fn(predictions, accept: str = "application/json"):
    return json.dumps({"predictions": predictions}), "application/json"
