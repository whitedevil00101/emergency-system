# Emergency Triage Prediction Model

A real-time clinical decision-support system that predicts whether a patient is in a **critical emergency** or **stable** condition based on vital signs.

> ⚠️ **Disclaimer:** This model is decision-support only. It is not a substitute for clinical judgment.

---

## Model Details

| Property | Value |
|---|---|
| Algorithm | Logistic Regression (Phase 1) |
| Dataset | KTAS (Korean Triage and Acuity Scale) |
| Threshold | 0.40 (tuned for safety) |
| Recall (Emergency) | 0.85 |
| F1 Score | 0.798 |
| AUC-ROC | 0.940 |
| Latency | < 2s |

## Input Features

| Feature | Description | Clinical Range |
|---|---|---|
| HR | Heart Rate (bpm) | 20–300 |
| SBP | Systolic Blood Pressure (mmHg) | 60–220 |
| DBP | Diastolic Blood Pressure (mmHg) | 30–150 |
| RR | Respiratory Rate (breaths/min) | 6–50 |
| BT | Body Temperature (°C) | 34–42 |
| Age | Patient Age (years) | 1–100 |

## Output Schema

```json
{
  "prediction": 1,
  "label": "Emergency",
  "risk_score": 0.9999,
  "warnings": [],
  "disclaimer": "DECISION-SUPPORT ONLY..."
}
```

- `prediction`: `1` = Emergency, `0` = Non-Emergency
- `risk_score`: probability float 0.0–1.0
- `warnings`: imputation notices for missing vitals

## Label Mapping

- **KTAS 1, 2, 3** → Emergency (1)
- **KTAS 4, 5** → Non-Emergency (0)

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/emergency-triage-model.git
cd emergency-triage-model
pip install -r requirements.txt
python predict.py
```

## Usage

```python
from predict import predict

result = predict({
    "HR": 142,
    "SBP": 78,
    "DBP": 48,
    "RR": 32,
    "BT": 39.8,
    "Age": 72
})
print(result)
# {"prediction": 1, "label": "Emergency", "risk_score": 0.9999, ...}
```

## Project Structure

```
emergency-triage-model/
├── predict.py              # Inference script (main entry point)
├── requirements.txt        # Python dependencies
├── model/
│   ├── triage_pipeline.pkl # Trained sklearn pipeline
│   └── metrics.json        # Evaluation metrics
├── triage_dataset.csv      # Synthetic KTAS dataset
└── README.md
```

## Replacing with Real Dataset

1. Download the Kaggle KTAS dataset
2. Ensure columns: `HR`, `SBP`, `DBP`, `RR`, `BT`, `Age`, `KTAS`
3. Replace `triage_dataset.csv`
4. Retrain by re-running the pipeline script
5. `predict.py` requires no changes

## Upgrade Gate (Phase 2)

If **Recall (Emergency) < 0.85** on the real dataset → upgrade to Random Forest or XGBoost.

---

## Ethics & Compliance

- No patient-identifiable data
- Model is decision-support only
- Disclaimer included in every prediction output
