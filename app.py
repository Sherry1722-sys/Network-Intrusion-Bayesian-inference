import streamlit as st
import pandas as pd
from src.bayesian_engine import EVIDENCE, update_risk

st.set_page_config(page_title="Network Intrusion Risk", page_icon="🛡️", layout="wide")
st.title("🛡️ Network Intrusion Risk")
st.subheader("Bayesian inference dashboard")
st.write("Update the estimated probability of suspicious activity as network evidence is observed.")

st.info("Educational prototype: likelihood ratios are illustrative assumptions, not trained or calibrated UNSW-NB15 parameters.")
prior = st.slider("Prior probability of suspicious activity", 0.01, 0.99, 0.10, 0.01)
st.markdown("### Observed evidence")
cols = st.columns(2)
observed = []
for i, (key, item) in enumerate(EVIDENCE.items()):
    with cols[i % 2]:
        if st.checkbox(item["label"], key=key):
            observed.append(key)

posterior, details = update_risk(prior, observed)
a, b, c = st.columns(3)
a.metric("Prior risk", f"{prior:.1%}")
b.metric("Updated risk", f"{posterior:.1%}")
c.metric("Evidence signals", len(observed))
st.progress(float(posterior), text="Posterior suspicious-activity probability")
st.markdown("### Evidence contribution")
if details:
    st.dataframe(pd.DataFrame(details), use_container_width=True, hide_index=True)
else:
    st.caption("Select one or more evidence signals to see how the estimate changes.")
st.markdown("### Interpretation")
if posterior >= 0.75:
    st.warning("High estimated risk in this illustrative model. Review the evidence and investigate through approved security procedures.")
elif posterior >= 0.35:
    st.warning("Moderate estimated risk. Additional verification may be appropriate.")
else:
    st.success("Low estimated risk under the selected assumptions. This does not prove the network is safe.")
st.caption("A Bayesian estimate depends on the prior and the likelihood assumptions. Do not use this demo as an automated security decision system.")
