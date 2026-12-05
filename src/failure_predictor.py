from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "data" / "loans_clean.parquet")
cats = ["grade", "sub_grade", "home_ownership", "verification_status",
        "purpose", "addr_state"]
df = pd.get_dummies(df, columns=cats, dtype="float32")
y = df["default"].values
split = df["split"].values
X = df.drop(columns=["default", "split", "issue_d", "issue_year"]).astype("float32")
tr, ca, te = split == "train", split == "calib", split == "test"

# 1) Ensemble of 3 XGBoost models (different seeds and depths)
probs = []
for seed, depth in [(0, 5), (1, 6), (2, 7)]:
    m = XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      n_jobs=-1, random_state=seed, eval_metric="logloss")
    m.fit(X[tr], y[tr])
    probs.append(m.predict_proba(X)[:, 1])
    print(f"Ensemble member {seed + 1}/3 done")
probs = np.array(probs)
p_mean = probs.mean(axis=0)
disagree = probs.std(axis=0)


def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(T, z, yy):
    q = np.clip(sigmoid(z / T), 1e-6, 1 - 1e-6)
    return -np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))


# 2) Temperature scaling, fitted on the calibration set only
z = logit(p_mean)
T = minimize_scalar(lambda t: nll(t, z[ca], y[ca]),
                    bounds=(0.1, 10), method="bounded").x
p = sigmoid(z / T)

print(f"Ensemble temperature T = {T:.3f}")

pred = (p >= 0.5).astype(int)
wrong = (pred != y).astype(int)
conf = np.maximum(p, 1 - p)
entropy = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))

# 3) Failure predictor: trained on calib, evaluated on test
feat = pd.DataFrame({
    "confidence": conf, "entropy": entropy, "disagreement": disagree,
    "margin": np.abs(p - 0.5),
    "int_rate": X["int_rate"].values, "dti": X["dti"].values,
    "fico_avg": X["fico_avg"].values, "annual_inc": X["annual_inc"].values,
    "loan_amnt": X["loan_amnt"].values,
})
fp = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                   tree_method="hist", n_jobs=-1, eval_metric="logloss")
fp.fit(feat[ca], wrong[ca])
risk = fp.predict_proba(feat)[:, 1]
trust = 1 - risk

print("\nAUROC for detecting wrong predictions (test set):")
print(f"  Confidence only : {roc_auc_score(wrong[te], 1 - conf[te]):.4f}")
print(f"  Failure predictor: {roc_auc_score(wrong[te], risk[te]):.4f}")

# 4) Risk-coverage: confidence vs learned trust score

idx = np.where(te)[0]
covs = np.linspace(0.1, 1.0, 10)


def acc_curve(score):
    order = idx[np.argsort(-score[idx])]
    return [(wrong[order[: int(c * len(order))]] == 0).mean() for c in covs]


a_conf, a_trust = acc_curve(conf), acc_curve(trust)
print("\nCoverage | accuracy (confidence) | accuracy (trust score)")
for c, a1, a2 in zip(covs, a_conf, a_trust):
    print(f"  {c:.1f}    |   {a1:.4f}   |   {a2:.4f}")

(ROOT / "docs").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(covs, a_conf, "o-", label="Confidence only")
ax.plot(covs, a_trust, "o-", label="Trust score (failure predictor)")
ax.set_xlabel("Coverage")
ax.set_ylabel("Accuracy on answered cases")
ax.set_title("Risk-coverage: confidence vs trust score")
ax.legend()
fig.savefig(ROOT / "docs" / "risk_coverage_trust.png", dpi=150, bbox_inches="tight")

# 5) SHAP explanation of the failure predictor

sample = feat[te].sample(5000, random_state=0)
sv = shap.TreeExplainer(fp).shap_values(sample)
plt.figure()
shap.summary_plot(sv, sample, show=False)
plt.savefig(ROOT / "docs" / "shap_failure.png", dpi=150, bbox_inches="tight")

np.savez_compressed(ROOT / "data" / "trust_preds.npz", y=y, split=split,
                    p=p, trust=trust, disagree=disagree)

print("\nSaved plots to docs/ and predictions to data/")