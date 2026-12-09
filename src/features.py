"""Cleaning and feature engineering for the UCI Diabetes 130-US Hospitals dataset.

Shared by training (local or SageMaker) and the inference endpoint, so the
exact same transformations run in both places.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "readmit_30d"
GROUP = "patient_nbr"

# Discharged to hospice or expired: these patients cannot be readmitted, so they are
# removed (standard practice since Strack et al., 2014).
EXCLUDED_DISCHARGE_IDS = {11, 13, 14, 19, 20, 21}

MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "prior_visits", "n_meds_changed", "n_meds_active", "age_years",
]

CATEGORICAL = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "medical_specialty", "diag_1_group", "diag_2_group", "diag_3_group",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed", "insulin", "metformin",
]

# Race and gender are NOT model inputs; they (and age) are kept to audit fairness.
# Age is used as a feature because it is clinically relevant to readmission risk.
SENSITIVE = ["race", "gender", "age"]

TOP_SPECIALTIES = 15


def icd9_group(code) -> str:
    """Map an ICD-9 code to the clinical chapter used in the original study."""
    if pd.isna(code) or code == "?":
        return "Missing"
    s = str(code)
    if s.startswith(("V", "E")):
        return "Other"
    try:
        v = float(s)
    except ValueError:
        return "Other"
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


RAW_DEFAULTS = {
    **{c: "No" for c in MED_COLS},
    "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
    "max_glu_serum": np.nan, "A1Cresult": np.nan, "medical_specialty": np.nan,
    "diag_1": np.nan, "diag_2": np.nan, "diag_3": np.nan, "race": np.nan,
    "gender": "Unknown", "change": "No", "diabetesMed": "No",
}


def clean(raw: pd.DataFrame, specialties: list[str] | None = None, filter_rows: bool = True) -> pd.DataFrame:
    """Raw UCI rows -> model-ready frame (features + target + sensitive + group).

    filter_rows=False is used at inference time so every input record gets a score.
    """
    df = raw.replace("?", np.nan).copy()
    for c, v in RAW_DEFAULTS.items():
        if c not in df:
            df[c] = v
    if filter_rows:
        df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)]
        df = df[df["gender"] != "Unknown/Invalid"]

    if "readmitted" in df:
        df[TARGET] = (df["readmitted"] == "<30").astype(int)

    for c in ["diag_1", "diag_2", "diag_3"]:
        df[f"{c}_group"] = df[c].map(icd9_group)

    df["prior_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    meds = df[MED_COLS]
    df["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
    df["n_meds_active"] = (meds != "No").sum(axis=1)
    # "[70-80)" -> 75
    df["age_years"] = df["age"].str.extract(r"\[(\d+)-").astype(float)[0] + 5

    spec = df["medical_specialty"].fillna("Unknown")
    keep = specialties if specialties is not None else spec.value_counts().index[:TOP_SPECIALTIES].tolist()
    df["medical_specialty"] = spec.where(spec.isin(keep), "Other")

    for c in ["max_glu_serum", "A1Cresult"]:
        df[c] = df[c].fillna("Not measured")
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[c] = df[c].astype(str)
    df["race"] = df["race"].fillna("Unknown")
    return df


def top_specialties(df: pd.DataFrame) -> list[str]:
    return df["medical_specialty"].fillna("Unknown").replace("?", "Unknown").value_counts().index[:TOP_SPECIALTIES].tolist()
