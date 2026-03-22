"""
Emergency Triage Prediction — Production Inference
Model: Logistic Regression (Phase 1)
Threshold: 0.40 (tuned for recall >= 0.85 on Emergency class)
DISCLAIMER: Decision-support only. Not a substitute for clinical judgment.
"""

import pickle
import numpy as np
import pandas as pd
from typing import Union

FEATURES = ['HR', 'SBP', 'DBP', 'RR', 'BT', 'Age']
THRESHOLD = 0.40
CLINICAL_BOUNDS = {
    'HR':  (20, 300),
    'SBP': (60, 220),
    'DBP': (30, 150),
    'RR':  (6, 50),
    'BT':  (34, 42),
    'Age': (1, 100),
}
DISCLAIMER = (
    "DECISION-SUPPORT ONLY. This output is not a substitute for "
    "clinical judgment. Always defer to qualified medical personnel."
)

# ── Load pipeline once at module level ──
with open('triage_pipeline.pkl', 'rb') as f:
    _PIPELINE = pickle.load(f)


def validate_input(data: dict) -> tuple[pd.DataFrame, list[str]]:
    """Validate and return (DataFrame, list_of_warnings)."""
    warnings = []
    row = {}
    for feat in FEATURES:
        val = data.get(feat)
        if val is None:
            warnings.append(f"{feat} missing — will be imputed with training median")
            row[feat] = np.nan
            continue
        try:
            val = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"{feat} must be numeric, got: {data[feat]!r}")
        lo, hi = CLINICAL_BOUNDS[feat]
        if not (lo <= val <= hi):
            raise ValueError(
                f"{feat}={val} outside clinical bounds [{lo}, {hi}]. "
                "Input rejected."
            )
        row[feat] = val
    return pd.DataFrame([row], columns=FEATURES), warnings


def predict(data: dict) -> dict:
    """
    Parameters
    ----------
    data : dict with keys HR, SBP, DBP, RR, BT, Age (floats)
           Missing keys → median imputation (warning issued)

    Returns
    -------
    dict:
        prediction  : int   0 = Non-Emergency | 1 = Emergency
        label       : str   "Emergency" | "Non-Emergency"
        risk_score  : float probability of Emergency (0.0 – 1.0)
        warnings    : list  any imputation or validation notes
        disclaimer  : str
    """
    X, warnings = validate_input(data)
    risk_score = float(_PIPELINE.predict_proba(X)[0, 1])
    prediction = int(risk_score >= THRESHOLD)
    return {
        "prediction": prediction,
        "label":      "Emergency" if prediction == 1 else "Non-Emergency",
        "risk_score": round(risk_score, 4),
        "warnings":   warnings,
        "disclaimer": DISCLAIMER,
    }


# ── CLI demo ──
if __name__ == "__main__":
    test_cases = [
        # Critical patient
        {"HR": 142, "SBP": 78, "DBP": 48, "RR": 32, "BT": 39.8, "Age": 72},
        # Stable patient
        {"HR": 76,  "SBP": 118, "DBP": 76, "RR": 16, "BT": 36.9, "Age": 34},
        # Missing BT (imputed)
        {"HR": 130, "SBP": 85,  "DBP": 55, "RR": 28, "Age": 65},
    ]
    for i, case in enumerate(test_cases, 1):
        result = predict(case)
        print(f"\n── Patient {i} ──")
        print(f"  Input      : {case}")
        print(f"  Prediction : {result['prediction']}  ({result['label']})")
        print(f"  Risk score : {result['risk_score']}")
        if result['warnings']:
            print(f"  Warnings   : {result['warnings']}")
        print(f"  {result['disclaimer']}")
