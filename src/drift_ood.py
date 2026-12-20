from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
meta = json.loads((MODELS / "meta.json").read_text())
cols, T = meta["columns"], meta["T"]
models = []
for i in range(3):
    m = xgb.XGBClassifier()
    m.load_model(str(MODELS / f"xgb_{i}.json"))
    models.append(m)

df = pd.read_parquet(ROOT / "data" / "loans_clean.parquet")
cats = ["grade", "sub_grade", "home_ownership", "verification_status",
        "purpose", "addr_state"]
NUM = ["loan_amnt", "term", "int_rate", "installment", "emp_length",
       "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths", "open_acc",
       "pub_rec", "revol_bal", "revol_util", "total_acc",
       "credit_age_years", "fico_avg"]
LOG = ["loan_amnt", "annual_inc", "revol_bal", "installment"]


def numeric_matrix(frame, med):
    m = frame[NUM].copy().fillna(med)
    for c in LOG:
        m[c] = np.log1p(m[c].clip(lower=0))
    return m.to_numpy(dtype="float64")


# Mahalanobis distance, fitted on the training years only
train = df[df["split"] == "train"]
med = train[NUM].median()
Mtr = numeric_matrix(train, med)
mu = Mtr.mean(0)
icov = np.linalg.pinv(np.cov(Mtr, rowvar=False))


def maha(frame):
    Z = numeric_matrix(frame, med) - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", Z, icov, Z))


def model_scores(frame):
    X = pd.get_dummies(
        frame.drop(columns=["default", "split", "issue_d", "issue_year"]),
        columns=cats, dtype="float32")
    X = X.reindex(columns=cols, fill_value=0).astype("float32")
    probs = np.array([m.predict_proba(X)[:, 1] for m in models])
    pm = np.clip(probs.mean(0), 1e-6, 1 - 1e-6)
    p = 1 / (1 + np.exp(-np.log(pm / (1 - pm)) / T))
    return 1 - np.maximum(p, 1 - p), probs.std(0)   # low confidence, disagreement


# 1) Temporal drift: do 2017-2018 loans sit farther from the training data?
sample = df.sample(300_000, random_state=0).copy()
sample["maha"] = maha(sample)
print("Mean Mahalanobis distance by issue year:")
print(sample.groupby("issue_year")["maha"].mean().round(3).to_string())
a, b = sample[sample["issue_year"] <= 2015], sample[sample["issue_year"] >= 2017]
auc_drift = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))],
                          np.r_[a["maha"], b["maha"]])
print(f"\nAUROC of Mahalanobis for 2012-15 vs 2017-18: {auc_drift:.4f} (0.5 = no drift visible)")

# 2) Artificial OOD sets built from real test loans
rng = np.random.default_rng(0)
idf = df[df["split"] == "test"].sample(20_000, random_state=1).copy()

extreme = idf.copy()
extreme["loan_amnt"] *= 5
extreme["annual_inc"] *= 0.1
extreme["dti"] *= 3
extreme["revol_bal"] *= 10

shuffled = idf.copy()
for c in NUM:
    shuffled[c] = rng.permutation(shuffled[c].values)

scores = {}
for name, frame in [("ID test", idf), ("OOD extreme", extreme), ("OOD shuffled", shuffled)]:
    lowconf, dis = model_scores(frame)
    scores[name] = {"low_confidence": lowconf, "disagreement": dis, "mahalanobis": maha(frame)}
    print("Scored", name)

rows = []
for ood in ["OOD extreme", "OOD shuffled"]:
    for sc in ["low_confidence", "disagreement", "mahalanobis"]:
        i, o = scores["ID test"][sc], scores[ood][sc]
        rows.append({"ood_set": ood, "score": sc,
                     "auroc": roc_auc_score(np.r_[np.zeros(len(i)), np.ones(len(o))], np.r_[i, o])})
res = pd.DataFrame(rows).round(4)
print("\nAUROC for separating normal loans from OOD loans:")
print(res.to_string(index=False))
res.to_csv(ROOT / "docs" / "ood_results.csv", index=False)

# 3) Save an OOD flag for the app (99th percentile of normal training loans)
thr = float(np.quantile(maha(train.sample(100_000, random_state=2)), 0.99))
np.savez(MODELS / "ood_params.npz", med=med.values, mu=mu, icov=icov, thr=thr)
for name in ["ID test", "OOD extreme", "OOD shuffled"]:
    print(f"Flagged as OOD at threshold {thr:.2f} | {name}: "
          f"{(scores[name]['mahalanobis'] > thr).mean():.1%}")
print("Saved docs/ood_results.csv and models/ood_params.npz")