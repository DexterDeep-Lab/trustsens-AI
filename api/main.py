from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import trust_engine as te

app = FastAPI(title="TrustSense AI API", version="1.0")
demo = pd.read_parquet(ROOT / "models" / "demo_sample.parquet")


def ensure_index():
    """Build the search index on first use (it is not stored on GitHub)."""
    if not (ROOT / "models" / "kb.index").exists():
        subprocess.run([sys.executable, str(ROOT / "src" / "build_index.py")], check=True)


class AssessRequest(BaseModel):
    loan_id: int
    overrides: dict[str, float] = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str
    verify: bool = False


class ExplainRequest(BaseModel):
    decision: str
    reason: str
    p_default: float
    trust_score: float
    disagreement: float
    ood_flag: bool
    top_factors: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "loans_available": len(demo)}


@app.get("/loans")
def loans(limit: int = 20):
    return {"loan_ids": [int(i) for i in demo.index[:limit]]}


@app.post("/assess")
def assess(req: AssessRequest):
    if req.loan_id not in demo.index:
        raise HTTPException(404, "loan_id not found in the demo sample")
    row = demo.loc[[req.loan_id], te.COLS].copy()
    for k, v in req.overrides.items():
        if k not in te.COLS:
            raise HTTPException(400, f"Unknown field: {k}")
        row[k] = v
    r = te.assess(row).iloc[0]
    contrib = te.MODELS_LIST[0].get_booster().predict(
        xgb.DMatrix(row[te.COLS]), pred_contribs=True)[0][:-1]
    top = pd.Series(contrib, index=te.COLS).sort_values(key=abs, ascending=False).head(6)
    return {
        "loan_id": req.loan_id,
        "decision": r["decision"],
        "reason": r["reason"],
        "p_default": round(float(r["p_default"]), 4),
        "trust_score": round(float(r["trust_score"]), 1),
        "disagreement": round(float(r["disagreement"]), 4),
        "ood_distance": round(float(r["ood_distance"]), 2),
        "ood_flag": bool(r["ood_distance"] > te.OOD_THR),
        "top_factors": [{"feature": k, "effect": round(float(v), 4)} for k, v in top.items()],
    }


@app.post("/ask")
def ask(req: AskRequest):
    try:
        ensure_index()
        import rag
        if req.verify:
            import self_consistency as sc
            r = sc.check(req.question)
            return {"answer": r["answer"], "reliability": r["label"], "why": r["why"],
                    "sources": [h["source"] for h in rag.retrieve(req.question)]}
        text, hits = rag.answer(req.question)
        return {"answer": text, "sources": [h["source"] for h in hits]}
    except Exception as e:
        raise HTTPException(500, f"Assistant error: {str(e)[:200]}")


@app.post("/explain")
def explain(req: ExplainRequest):
    try:
        ensure_index()
        import rag
    except Exception as e:
        return {"text": f"Setup error: {str(e)[:200]}"}
    factors = ", ".join(
        f"{f['feature']} ({'raises' if f['effect'] > 0 else 'lowers'} risk)"
        for f in req.top_factors)
    prompt = (
        "Explain this loan-risk decision to a loan officer in 3 to 4 plain sentences. "
        "Use only the facts below and do not invent anything.\n"
        f"Decision: {req.decision}. Reason: {req.reason}. "
        f"Calibrated default probability: {req.p_default:.1%}. "
        f"Trust score: {req.trust_score:.0f}/100. "
        f"Model disagreement: {req.disagreement:.3f}. "
        f"Out-of-distribution flag: {req.ood_flag}. Main factors: {factors}.")
    last = ""
    for wait in (0, 5, 15):
        time.sleep(wait)
        try:
            r = rag.client.models.generate_content(model=rag.MODEL, contents=prompt)
            return {"text": r.text}
        except Exception as e:
            last = str(e)
            if "503" not in last and "UNAVAILABLE" not in last:
                break
    return {"text": f"Gemini error: {last[:200]}"}