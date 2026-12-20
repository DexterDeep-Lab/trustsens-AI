from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

st.set_page_config(page_title="TrustSense AI", layout="wide")


@st.cache_resource
def load():
    meta = json.loads((MODELS / "meta.json").read_text())
    models = []
    for i in range(3):
        m = xgb.XGBClassifier()
        m.load_model(str(MODELS / f"xgb_{i}.json"))
        models.append(m)
    demo = pd.read_parquet(MODELS / "demo_sample.parquet")
    return meta, models, demo


meta, models, demo = load()
cols = meta["columns"]

st.title("TrustSense AI")
st.caption("A loan-default model that knows when its own prediction should not be trusted.")

tab1, tab2 = st.tabs(["Check a loan", "Evidence"])

with tab1:
    st.sidebar.header("Pick a loan (2017-2018 test data)")
    idx = st.sidebar.selectbox("Sample loan", list(demo.index)[:300])
    row = demo.loc[[idx], cols].copy()
    st.sidebar.write(f"Grade: **{demo.loc[idx, 'grade_raw']}** | Purpose: **{demo.loc[idx, 'purpose_raw']}**")
    st.sidebar.subheader("Edit key fields (optional)")

    for c in ["loan_amnt", "int_rate", "dti", "annual_inc", "fico_avg"]:
        orig = row[c].iloc[0]
        start = 0.0 if np.isnan(orig) else float(orig)
        val = st.sidebar.number_input(c, value=start, key=f"{c}_{idx}")
        if val != start:
            row[c] = val

    probs = np.array([m.predict_proba(row)[:, 1][0] for m in models])
    p_mean = float(probs.mean())
    disagree = float(probs.std())
    z = np.log(np.clip(p_mean, 1e-6, 1 - 1e-6) / (1 - np.clip(p_mean, 1e-6, 1 - 1e-6)))
    p = float(1 / (1 + np.exp(-z / meta["T"])))

    def pred_set(q):
        s = []
        if p <= q:
            s.append("Repaid")
        if (1 - p) <= q:
            s.append("Default")
        return s

    s05, s10 = pred_set(meta["q05"]), pred_set(meta["q10"])
    if len(s05) == 1:
        decision, msg = "ANSWER", "success"
    elif len(s10) == 1:
        decision, msg = "ANSWER WITH CAUTION", "warning"
    else:
        decision, msg = "SEND TO HUMAN REVIEW", "error"

    c1, c2, c3 = st.columns(3)
    c1.metric("Default probability (calibrated)", f"{p:.1%}")
    c2.metric("Model disagreement", f"{disagree:.3f}")
    c3.metric("Trust (confidence)", f"{max(p, 1 - p):.1%}")
    getattr(st, msg)(f"Decision: {decision}")
    st.write(f"Prediction set at 95% coverage: {s05 or ['none']} | at 90% coverage: {s10 or ['none']}")
    actual = "Defaulted" if demo.loc[idx, "default"] == 1 else "Repaid"
    st.caption(f"Actual outcome in the data (for demo only): {actual}")

    contrib = models[0].get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    top = pd.Series(contrib, index=cols).sort_values(key=abs, ascending=False).head(8)
    st.subheader("What pushed the risk up or down (SHAP)")
    st.bar_chart(top)

with tab2:
    for f, cap in [("reliability.png", "Calibration before and after temperature scaling"),
                   ("risk_coverage.png", "Accuracy rises as the model abstains"),
                   ("risk_coverage_trust.png", "Confidence vs learned trust score"),
                   ("shap_failure.png", "What drives model errors")]:
        if (DOCS / f).exists():
            st.image(str(DOCS / f), caption=cap, width=550)