import io
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src.bayesian_engine import EVIDENCE, PRESETS, risk_level, update_risk

st.set_page_config(page_title="Sentinel | Network Risk", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1450px;}
.hero {padding: 1.35rem 1.5rem; border: 1px solid rgba(128,128,128,.25); border-radius: 16px; background: linear-gradient(115deg, rgba(30,90,150,.13), rgba(30,160,140,.07)); margin-bottom: 1rem;}
.hero h1 {margin: 0; font-size: 2rem;}
.hero p {margin: .35rem 0 0 0; opacity: .78;}
.small-muted {opacity: .7; font-size: .88rem;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); padding: 13px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "selected" not in st.session_state:
    st.session_state.selected = []

with st.sidebar:
    st.title("🛡️ Sentinel")
    st.caption("Bayesian Network Risk Monitor")
    st.divider()
    st.subheader("Analysis settings")
    prior = st.slider("Baseline prior probability", 1, 50, 10, help="Starting probability before the selected evidence is considered.") / 100
    medium_threshold = st.slider("Moderate risk threshold", 10, 60, 35) / 100
    high_threshold = st.slider("High risk threshold", 40, 95, 75) / 100
    if high_threshold <= medium_threshold:
        st.error("High threshold must be greater than moderate threshold.")
        st.stop()
    st.divider()
    st.subheader("Scenario presets")
    preset = st.selectbox("Load a scenario", list(PRESETS))
    if st.button("Apply scenario", use_container_width=True):
        st.session_state.selected = PRESETS[preset].copy()
        for evidence_key in EVIDENCE:
            st.session_state[f"evidence_{evidence_key}"] = evidence_key in st.session_state.selected
        st.rerun()
    if st.button("Clear selected evidence", use_container_width=True):
        st.session_state.selected = []
        for evidence_key in EVIDENCE:
            st.session_state[f"evidence_{evidence_key}"] = False
        st.rerun()
    st.caption("Prototype v1.1 • Explainable Bayesian model")

st.markdown('<div class="hero"><h1>Network Intrusion Risk Dashboard</h1><p>Evidence-driven risk estimation • Explainable inference • Scenario analysis</p></div>', unsafe_allow_html=True)
st.warning("Research prototype: likelihood ratios are illustrative assumptions, not trained or calibrated from UNSW-NB15. Results are not validated detection accuracy and must not drive automated security actions.", icon="⚠️")

st.subheader("1. Select observed evidence")
st.write("Choose signals that have been identified by your authorized monitoring environment. The estimate updates as selections change.")
groups = {}
for key, item in EVIDENCE.items():
    groups.setdefault(item["category"], []).append((key, item))
for category, items in groups.items():
    with st.expander(f"{category} signals", expanded=True):
        cols = st.columns(2)
        for i, (key, item) in enumerate(items):
            with cols[i % 2]:
                checked = st.checkbox(item["label"], value=key in st.session_state.selected, key=f"evidence_{key}", help=item["description"])
                if checked and key not in st.session_state.selected:
                    st.session_state.selected.append(key)
                elif not checked and key in st.session_state.selected:
                    st.session_state.selected.remove(key)

selected = [key for key in EVIDENCE if key in st.session_state.selected]
posterior, details = update_risk(prior, selected)
level = risk_level(posterior, medium_threshold, high_threshold)
st.divider()
st.subheader("2. Risk assessment")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Baseline probability", f"{prior:.1%}")
m2.metric("Updated probability", f"{posterior:.1%}", delta=f"{(posterior-prior)*100:+.1f} percentage points")
m3.metric("Signals selected", str(len(selected)))
m4.metric("Risk classification", level)
st.progress(float(posterior), text=f"Estimated suspicious-activity probability: {posterior:.1%}")
if level == "High":
    st.error("High estimated risk under the current assumptions. Review the underlying events and follow your organization's incident-response process.")
elif level == "Moderate":
    st.warning("Moderate estimated risk. Validate the events and gather additional context.")
else:
    st.success("Low estimated risk under the current assumptions. A low score does not establish that the environment is safe.")

left, right = st.columns([1.15, 1])
with left:
    st.markdown("#### Evidence explanation")
    if details:
        view = pd.DataFrame(details)[["Evidence", "Category", "Likelihood ratio (illustrative)", "Description"]]
        st.dataframe(view, use_container_width=True, hide_index=True)
    else:
        st.info("No evidence selected. The posterior remains equal to the baseline probability.")
with right:
    st.markdown("#### Probability comparison")
    chart = pd.DataFrame({"Stage": ["Baseline", "After evidence"], "Probability": [prior, posterior]}).set_index("Stage")
    st.bar_chart(chart, y="Probability", use_container_width=True)
    st.caption("The chart shows model probabilities, not observed attack rates.")

st.divider()
st.subheader("3. Sensitivity and audit")
st.write("See how the result changes under different baseline assumptions while keeping the selected evidence fixed.")
sensitivity = []
for p in [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
    value, _ = update_risk(p, selected)
    sensitivity.append({"Baseline probability": f"{p:.0%}", "Posterior probability": value})
st.dataframe(pd.DataFrame(sensitivity), use_container_width=True, hide_index=True)

if st.button("Save this assessment to session history", type="primary"):
    st.session_state.history.append({
        "Recorded (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "Prior": prior,
        "Posterior": posterior,
        "Risk level": level,
        "Evidence count": len(selected),
        "Evidence": ", ".join(EVIDENCE[k]["label"] for k in selected) or "None",
    })
    st.success("Assessment saved in this browser session.")

if st.session_state.history:
    st.markdown("#### Session assessment history")
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True, hide_index=True)
    csv = history_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download assessment history (CSV)", data=csv, file_name="network_risk_assessment_history.csv", mime="text/csv")
else:
    st.caption("No assessments saved in this session yet.")

report = pd.DataFrame(details)
summary = pd.DataFrame([{
    "Generated UTC": datetime.now(timezone.utc).isoformat(),
    "Prior probability": prior,
    "Posterior probability": posterior,
    "Risk classification": level,
    "Selected evidence": "; ".join(EVIDENCE[k]["label"] for k in selected) or "None",
    "Model status": "Illustrative, uncalibrated likelihood ratios",
}])
buffer = io.StringIO()
summary.to_csv(buffer, index=False)
st.download_button("Export current assessment (CSV)", data=buffer.getvalue(), file_name="network_risk_assessment.csv", mime="text/csv")

with st.expander("Model methodology and limitations"):
    st.markdown("""
    **Method:** The prototype converts the prior probability to odds, multiplies the odds by an illustrative likelihood ratio for each selected signal, then converts the updated odds back to a probability.

    **Assumption:** The simple implementation treats selected signals as conditionally independent. Real network indicators can be correlated, so multiplying likelihood ratios may overstate confidence.

    **For a research-grade version:** estimate likelihoods from a properly prepared training split, calibrate on validation data, evaluate on held-out data, and report precision, recall, F1, ROC-AUC, PR-AUC and calibration. Document dataset provenance and class imbalance.
    """)

st.divider()
st.subheader("4. Train and evaluate with your own dataset")
st.write("Upload a labeled CSV dataset to train a separate Naive Bayes baseline and inspect held-out evaluation metrics. This is an optional experiment; it does not replace the illustrative evidence panel above.")
uploaded_dataset = st.file_uploader("Upload labeled network dataset (CSV)", type=["csv"], key="network_dataset_upload")
if uploaded_dataset is not None:
    try:
        dataset = pd.read_csv(uploaded_dataset, low_memory=False)
        st.success(f"Dataset loaded: {dataset.shape[0]:,} rows and {dataset.shape[1]:,} columns.")
        st.dataframe(dataset.head(5), use_container_width=True, hide_index=True)
        target_column = st.selectbox("Select the label / target column", options=list(dataset.columns), index=(list(dataset.columns).index("label") if "label" in dataset.columns else len(dataset.columns)-1))
        test_fraction = st.slider("Test data proportion", 0.10, 0.40, 0.25, 0.05)
        st.caption("For faster processing, datasets larger than 100,000 rows are sampled. Remove direct identifiers and leakage columns before training.")
        if st.button("Train and evaluate Naive Bayes model", type="primary"):
            with st.spinner("Preparing data and evaluating model..."):
                from src.dataset_model import train_dataset_model
                trained_model, metrics = train_dataset_model(dataset, target_column, test_size=test_fraction)
                st.session_state["dataset_model_metrics"] = metrics
                st.session_state["dataset_model_object"] = trained_model
        if "dataset_model_metrics" in st.session_state:
            metrics = st.session_state["dataset_model_metrics"]
            st.markdown("#### Held-out test results")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
            q2.metric("Precision (weighted)", f"{metrics['precision_weighted']:.1%}")
            q3.metric("Recall (weighted)", f"{metrics['recall_weighted']:.1%}")
            q4.metric("F1 (weighted)", f"{metrics['f1_weighted']:.1%}")
            st.caption(f"Rows used: {metrics['rows_used']:,} • Train: {metrics['train_rows']:,} • Test: {metrics['test_rows']:,} • Features: {metrics['features_used']:,}")
            labels = metrics["classes"]
            cm = pd.DataFrame(metrics["confusion_matrix"], index=[f"Actual: {x}" for x in labels], columns=[f"Predicted: {x}" for x in labels])
            st.markdown("#### Confusion matrix")
            st.dataframe(cm, use_container_width=True)
            report_df = pd.DataFrame(metrics["classification_report"]).transpose()
            st.markdown("#### Per-class performance")
            st.dataframe(report_df, use_container_width=True)
            st.download_button("Download classification report (CSV)", report_df.to_csv().encode("utf-8"), "classification_report.csv", "text/csv")
    except Exception as exc:
        st.error(f"Could not process this dataset: {exc}")
        st.info("Check that the CSV has a label column with at least two classes, and that it contains usable feature columns.")

st.caption("Sentinel is an educational decision-support demonstration. Verify findings with authorized tools and human review.")
