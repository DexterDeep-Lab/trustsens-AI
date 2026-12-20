from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

df = pd.read_parquet(ROOT / "data" / "loans_clean.parquet")
raw = df[["grade", "purpose"]].copy()
cats = ["grade", "sub_grade", "home_ownership", "verification_status",
        "purpose", "addr_state"]
df = pd.get_dummies(df, columns=cats, dtype="float32")
y = df["default"].values
split = df["split"].values
X = df.drop(columns=["default", "split", "issue_d", "issue_year"]).astype("float32")
tr, ca, te = split == "train", split == "calib", split == "test"

probs_ca = []
for i, (seed, depth) in enumerate([(0, 5), (1, 6), (2, 7)]):
    m = XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      n_jobs=-1, random_state=seed, eval_metric="logloss")
    m.fit(X[tr], y[tr])
    m.save_model(str(MODELS / f"xgb_{i}.json"))
    probs_ca.append(m.predict_proba(X[ca])[:, 1])
    print(f"Model {i + 1}/3 saved")

p_mean = np.mean(probs_ca, axis=0)
yc = y[ca]


def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(T):
    q = np.clip(sigmoid(logit(p_mean) / T), 1e-6, 1 - 1e-6)
    return -np.mean(yc * np.log(q) + (1 - yc) * np.log(1 - q))


T = minimize_scalar(nll, bounds=(0.1, 10), method="bounded").x
p = sigmoid(logit(p_mean) / T)

# conformal thresholds
s = 1 - np.where(yc == 1, p, 1 - p)
n = len(s)
meta = {"T": float(T), "columns": list(X.columns)}
for alpha, name in [(0.05, "q05"), (0.10, "q10")]:
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    meta[name] = float(np.quantile(s, level, method="higher"))
(MODELS / "meta.json").write_text(json.dumps(meta))
print("T =", round(T, 3), "| q05 =", round(meta["q05"], 4), "| q10 =", round(meta["q10"], 4))

# demo sample from the 2017-2018 test loans
demo = X[te].sample(2000, random_state=0)
idx = demo.index
demo["default"] = y[idx]
demo["grade_raw"] = raw.loc[idx, "grade"].values
demo["purpose_raw"] = raw.loc[idx, "purpose"].values
demo.to_parquet(MODELS / "demo_sample.parquet")
print("Saved models and demo sample to", MODELS)