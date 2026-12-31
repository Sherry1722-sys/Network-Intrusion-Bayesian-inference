# Network Intrusion Risk — Bayesian Inference

**Sentinel** is an interactive Streamlit dashboard demonstrating explainable Bayesian risk updates from network-security evidence.

## Features
- Professional dashboard layout and risk classification
- 12 evidence indicators grouped by category
- Scenario presets for common monitoring situations
- Adjustable prior probability and risk thresholds
- Explainable likelihood-ratio contribution table
- Baseline vs posterior probability visualization
- Sensitivity analysis across prior assumptions
- Session assessment history and CSV exports
- Model methodology and limitations panel

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Research integrity
Likelihood ratios are illustrative assumptions. They are **not trained or calibrated UNSW-NB15 parameters**. The current app does not claim measured detection accuracy. Its simple calculation assumes conditional independence between selected signals, which may not hold in real networks.

For empirical research, estimate likelihoods from a properly split dataset, calibrate probabilities on validation data, and evaluate on held-out data. Report precision, recall, F1, ROC-AUC, PR-AUC and calibration.

This project is an educational decision-support prototype, not a production intrusion detector.
