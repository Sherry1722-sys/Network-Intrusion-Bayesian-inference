# Network Intrusion Risk — Bayesian Inference

**Sentinel** is a Streamlit dashboard for explainable Bayesian risk updates and optional dataset-backed Naive Bayes experiments.

## Features
- Professional risk dashboard with adjustable prior and risk thresholds
- 12 evidence indicators grouped by security category
- Scenario presets, evidence explanations and sensitivity analysis
- Session history and CSV exports
- Upload a labeled CSV dataset and train a Naive Bayes baseline
- Held-out accuracy, weighted precision, recall, F1, confusion matrix and per-class report

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset experiment
Upload a labeled CSV in the app and select the target column (for UNSW-NB15 this is commonly `label`, depending on the downloaded file). The app samples at most 100,000 rows for practical runtime and evaluates a Naive Bayes pipeline on a held-out split.

Before training, remove direct identifiers and leakage columns, check class balance, and ensure train/test splitting is appropriate for your research question. The built-in evaluation is a baseline experiment, not a guarantee of generalization.

## Research integrity
The manual evidence panel still uses illustrative likelihood ratios, not trained or calibrated UNSW-NB15 parameters. The optional uploaded-dataset model is trained only when you provide data. Its metrics apply only to that uploaded dataset and split; they are not proof of production detection performance.
