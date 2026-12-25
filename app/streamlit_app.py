from pathlib import Path
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
MODELS, DOCS = ROOT / "models", ROOT / "docs"
API = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="TrustSense AI", layout="wide")


@st.cache_resource
def load_demo():
    return pd.read_parquet(MODELS / "demo_sample.parquet")


def post(path, payload):
    r = requests.post(f"{API}{path}", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


@st.cache_resource
def start_api():
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app",
         "--host", "127.0.0.1", "--port", "8000"], cwd=str(ROOT))


def api_ready():
    try:
        requests.get(f"{API}/health", timeout=2).raise_for_status()
        return True
    except Exception:
        return False


if not api_ready():
    start_api()
    with st.spinner("Starting the TrustSense backend (about 30 seconds)..."):
        for _ in range(60):
            if api_ready():
                break
            time.sleep(1)
    if not api_ready():
        st.error("The backend did not start. Check the app logs.")
        st.stop()

demo = load_demo()
if "calls" not in st.session_state:
    st.session_state["calls"] = 0
slot = st.sidebar.empty()

st.title("TrustSense AI")
st.caption("A loan-default model that knows when its own prediction should not be trusted.")
tab1, tab2, tab3 = st.tabs(["Check a loan", "Policy assistant", "Evidence"])

with tab1:
    st.sidebar.header("Pick a loan (2017-2018 test data)")
    idx = st.sidebar.selectbox("Sample loan", list(demo.index)[:300])
    st.sidebar.write(f"Grade: **{demo.loc[idx, 'grade_raw']}** | Purpose: **{demo.loc[idx, 'purpose_raw']}**")
    st.sidebar.subheader("Edit key fields (optional)")
    overrides = {}
    for c in ["loan_amnt", "int_rate", "dti", "annual_inc", "fico_avg"]:
        orig = demo.loc[idx, c]
        start = 0.0 if np.isnan(orig) else float(orig)
        val = st.sidebar.number_input(c, value=start, key=f"{c}_{idx}")
        if val != start:
            overrides[c] = float(val)

    res = post("/assess", {"loan_id": int(idx), "overrides": overrides})
    box = {"ANSWER": st.success, "ANSWER WITH CAUTION": st.warning,
           "SEND TO HUMAN REVIEW": st.error}
    box[res["decision"]](f"Decision: {res['decision']}. {res['reason']}.")
    if res["ood_flag"]:
        st.warning("Out-of-distribution warning: this applicant looks unlike the training data.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Default probability", f"{res['p_default']:.1%}")
    c2.metric("Trust score", f"{res['trust_score']:.0f} / 100")
    c3.metric("Model disagreement", f"{res['disagreement']:.3f}")
    c4.metric("OOD distance", f"{res['ood_distance']:.1f}")
    st.progress(int(max(0, min(100, res["trust_score"]))))
    actual = "Defaulted" if demo.loc[idx, "default"] == 1 else "Repaid"
    st.caption(f"Actual outcome in the data (for demo only): {actual}")

    st.subheader("What pushed the risk up or down (SHAP)")
    st.bar_chart(pd.Series({f["feature"]: f["effect"] for f in res["top_factors"]}))

    st.subheader("Plain-language explanation (Gemini)")
    sig = f"{idx}|{res['p_default']}|{res['decision']}"
    if st.button("Explain this decision (1 Gemini call)"):
        try:
            out = post("/explain", {k: res[k] for k in
                       ["decision", "reason", "p_default", "trust_score",
                        "disagreement", "ood_flag", "top_factors"]})
            st.session_state["expl"] = (sig, out["text"])
        except Exception as e:
            st.session_state["expl"] = (sig, f"Error: {str(e)[:200]}")
        st.session_state["calls"] += 1
    if st.session_state.get("expl", ("", ""))[0] == sig:
        st.info(st.session_state["expl"][1])

with tab2:
    st.write("Ask about the decision policy or the lending guidelines. Answers come only from the documents.")
    q = st.text_input("Your question", "What does ANSWER WITH CAUTION mean?")
    verify = st.checkbox("Also run the reliability check (3 Gemini calls instead of 1)")
    if st.button("Ask") and q.strip():
        try:
            out = post("/ask", {"question": q, "verify": verify})
            st.session_state["calls"] += 3 if verify else 1
            st.write(out["answer"])
            if verify:
                st.write(f"Reliability: **{out['reliability']}** ({out['why']})")
            st.caption("Sources: " + ", ".join(dict.fromkeys(out["sources"])))
        except Exception as e:
            st.error(f"Assistant error: {str(e)[:200]}")

with tab3:
    for f, cap in [("reliability.png", "Calibration before and after temperature scaling"),
                   ("risk_coverage.png", "Accuracy rises as the model abstains"),
                   ("risk_coverage_trust.png", "Confidence vs learned trust score"),
                   ("shap_failure.png", "What drives model errors")]:
        if (DOCS / f).exists():
            st.image(str(DOCS / f), caption=cap, width=550)
    for f, cap in [("ablation.csv", "Ablation study"), ("trust_decisions.csv", "Decisions on the test set"),
                   ("ood_results.csv", "OOD detection")]:
        if (DOCS / f).exists():
            st.subheader(cap)
            st.dataframe(pd.read_csv(DOCS / f))

slot.metric("Gemini calls this session", st.session_state["calls"])