from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

meta = json.loads((MODELS / "meta.json").read_text())
COLS, T, Q05, Q10 = meta["columns"], meta["T"], meta["q05"], meta["q10"]

_params = MODELS / "trust_params.json"
DIS_THR = json.loads(_params.read_text())["dis_thr"] if _params.exists() else 0.03

_ood = np.load(MODELS / "ood_params.npz", allow_pickle=True)
OOD_MED, OOD_MU, OOD_ICOV, OOD_THR = _ood["med"], _ood["mu"], _ood["icov"], float(_ood["thr"])

NUM = ["loan_amnt", "term", "int_rate", "installment", "emp_length",
       "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths", "open_acc",
       "pub_rec", "revol_bal", "revol_util", "total_acc",
       "credit_age_years", "fico_avg"]
LOG = ["loan_amnt", "annual_inc", "revol_bal", "installment"]

MODELS_LIST = []
for i in range(3):
    m = xgb.XGBClassifier()
    m.load_model(str(MODELS / f"xgb_{i}.json"))
    MODELS_LIST.append(m)


def mahalanobis(X):
    m = X[NUM].astype("float64").copy()
    m = m.fillna(pd.Series(OOD_MED, index=NUM))
    for c in LOG:
        m[c] = np.log1p(m[c].clip(lower=0))
    Z = m.to_numpy() - OOD_MU
    return np.sqrt(np.einsum("ij,jk,ik->i", Z, OOD_ICOV, Z))


def raw_scores(X):
    """Returns calibrated default probability, ensemble disagreement, OOD distance."""
    X = X.reindex(columns=COLS)
    probs = np.array([m.predict_proba(X)[:, 1] for m in MODELS_LIST])
    pm = np.clip(probs.mean(0), 1e-6, 1 - 1e-6)
    p = 1 / (1 + np.exp(-np.log(pm / (1 - pm)) / T))
    return p, probs.std(0), mahalanobis(X)


def decide(p, dis, dist, dis_thr=None):
    dis_thr = DIS_THR if dis_thr is None else dis_thr
    s05 = (p <= Q05).astype(int) + ((1 - p) <= Q05).astype(int)
    s10 = (p <= Q10).astype(int) + ((1 - p) <= Q10).astype(int)
    ood = dist > OOD_THR
    hi_dis = dis > dis_thr
    conds = [ood, (s05 == 1) & hi_dis, s05 == 1, s10 == 1]
    decision = np.select(
        conds,
        ["SEND TO HUMAN REVIEW", "ANSWER WITH CAUTION", "ANSWER", "ANSWER WITH CAUTION"],
        default="SEND TO HUMAN REVIEW")
    reason = np.select(
        conds,
        ["Unusual applicant profile (far from the training data)",
         "Clear outcome, but the ensemble models disagree",
         "Clear outcome at 95% coverage",
         "Clear outcome at 90% coverage but not at 95%"],
        default="The model cannot separate repayment from default at 90% coverage")
    conf = (np.maximum(p, 1 - p) - 0.5) * 2
    trust = 100 * conf * np.where(ood, 0.3, 1.0) * (1 - 0.3 * np.minimum(dis / dis_thr, 1))
    return decision, reason, trust


def assess(X):
    p, dis, dist = raw_scores(X)
    decision, reason, trust = decide(p, dis, dist)
    return pd.DataFrame({"p_default": p, "disagreement": dis, "ood_distance": dist,
                         "trust_score": trust, "decision": decision, "reason": reason},
                        index=X.index)