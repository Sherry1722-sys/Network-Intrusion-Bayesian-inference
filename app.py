import io
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from src.bayesian_engine import EVIDENCE, PRESETS, risk_level, update_risk
from src.unsw_model import train_and_evaluate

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
st.info("UNSW-NB15 machine-learning evaluation is shown below. The interactive Bayesian evidence panel remains a separate explainable demonstration; its hand-set likelihood ratios are not learned from the dataset.", icon="ℹ️")

st.subheader("UNSW-NB15 trained intrusion classifier")
st.write("The app verifies the dataset files by SHA-256, checks the documented partition sizes, trains on the training split, and reports performance only on the held-out testing split.")
if st.button("Start / rerun UNSW-NB15 training", type="primary", use_container_width=False):
    st.cache_resource.clear()
    st.cache_data.clear()
try:
    with st.spinner("Verifying UNSW-NB15 files and training the classifier. This may take a few minutes on first run..."):
        trained_model, ml_metrics, ml_report, ml_matrix, ml_metadata = train_and_evaluate()
    st.success("Training and held-out evaluation completed.")
    metric_cols = st.columns(6)
    for col, (metric_name, metric_value) in zip(metric_cols, ml_metrics.items()):
        col.metric(metric_name, f"{metric_value:.3f}")
    detail_left, detail_right = st.columns([1, 1])
    with detail_left:
        st.markdown("#### Held-out confusion matrix")
        st.dataframe(
            pd.DataFrame(ml_matrix, index=["Actual normal", "Actual attack"],
                         columns=["Predicted normal", "Predicted attack"]),
            use_container_width=True
        )
    with detail_right:
        st.markdown("#### Classification report")
        st.dataframe(ml_report.round(3), use_container_width=True)
    st.caption(
        f"Verified partitions: {ml_metadata['train_rows']:,} training rows and "
        f"{ml_metadata['test_rows']:,} testing rows • "
        f"{ml_metadata['feature_count']} input features "
        f"({ml_metadata['numeric_count']} numeric, {ml_metadata['categorical_count']} categorical). "
        "Target: binary label (0 = normal, 1 = attack)."
    )
    st.caption("The model excludes the target, attack_cat, and record ID from its input features. Metrics are computed on the separate test partition.")
except Exception as model_error:
    st.error(f"UNSW-NB15 training is not available yet: {model_error}")
    st.info("The classifier will train after the dataset files pass checksum and partition validation. The Bayesian demonstration below remains available independently.")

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

# Dynamic emergency alert for every evidence category.
# Any selected signal triggers the warning; stronger wording follows the risk level.
if selected:
    alert_title = "🚨 SECURITY EMERGENCY — SUSPICIOUS ACTIVITY DETECTED"
    alert_detail = ", ".join(EVIDENCE[key]["label"] for key in selected)
    if level == "High":
        alert_detail = "HIGH RISK: " + alert_detail
    elif level == "Moderate":
        alert_detail = "POTENTIAL RISK: " + alert_detail
    else:
        alert_detail = "Review these observed indicators: " + alert_detail
    st.markdown("""
    <style>
    @keyframes sentinel-red-pulse {
        0%, 100% { background: rgba(150, 0, 0, .16); border-color: #ff3434; box-shadow: 0 0 5px rgba(255, 35, 35, .35); }
        50% { background: rgba(255, 0, 0, .32); border-color: #ff7777; box-shadow: 0 0 22px rgba(255, 35, 35, .85); }
    }
    .sentinel-emergency {
        animation: sentinel-red-pulse 1s ease-in-out infinite;
        border: 2px solid #ff3434;
        border-radius: 14px;
        padding: 18px 20px;
        margin: 12px 0 18px 0;
        color: #fff;
        font-weight: 700;
    }
    .sentinel-emergency small { display: block; font-weight: 400; margin-top: 6px; color: #ffe1e1; }
    </style>
    """, unsafe_allow_html=True)
    st.markdown(
        f'<div class="sentinel-emergency">{alert_title}<small>{alert_detail}</small>'
        '<small>Potentially unauthorized or unusual activity may be occurring. Verify the events and follow your organization\'s approved incident-response procedure.</small></div>',
        unsafe_allow_html=True
    )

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
        "Recorded (Pakistan time)": datetime.now(ZoneInfo("Asia/Karachi")).strftime("%d %b %Y, %I:%M:%S %p"),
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

st.caption("Sentinel is an educational decision-support demonstration. Verify findings with authorized tools and human review.")
