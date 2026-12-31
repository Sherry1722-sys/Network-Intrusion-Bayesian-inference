# Network Intrusion Risk — Bayesian Inference

**Sentinel** is a Streamlit dashboard for explainable Bayesian risk updates.

## Features
- Professional risk dashboard with adjustable prior and risk thresholds
- 12 evidence indicators grouped by security category
- Scenario presets, evidence explanations and sensitivity analysis
- Session history and CSV exports
- Model methodology and limitations panel

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Research integrity
The manual evidence panel uses illustrative likelihood ratios, not trained or calibrated UNSW-NB15 parameters. It assumes selected signals are conditionally independent, although real network indicators can be correlated. Results are educational estimates, not validated production detection performance or a substitute for authorized security tools and human review.
