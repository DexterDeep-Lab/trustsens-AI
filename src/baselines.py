from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "data" / "loans_clean.parquet")

# one-hot encode text columns
cats = ["grade", "sub_grade", "home_ownership", "verification_status",
        "purpose", "addr_state"]
df = pd.get_dummies(df, columns=cats, dtype="float32")

y = df["default"].values
split = df["split"].values
X = df.drop(columns=["default", "split", "issue_d", "issue_year"]).astype("float32")
tr, ca, te = split == "train", split == "calib", split == "test"


def ece(y_true, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return total


def report(name, y_true, p):
    pred = (p >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "auroc": roc_auc_score(y_true, p),
        "ece": ece(y_true, p),
    }


rows, preds = [], {}

# 1) Logistic regression (needs filled blanks and scaling)
med = X[tr].median()
Xs = X.fillna(med)
scaler = StandardScaler().fit(Xs[tr])
Xs = scaler.transform(Xs)
lr = LogisticRegression(max_iter=300)
lr.fit(Xs[tr], y[tr])
p_lr = lr.predict_proba(Xs)[:, 1]
preds["logreg"] = p_lr
for nm, m in [("calib", ca), ("test", te)]:
    rows.append({"set": nm, **report("LogisticRegression", y[m], p_lr[m])})
    
print("Logistic regression done")

# 2) XGBoost (handles blanks itself)
xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    tree_method="hist", n_jobs=-1, eval_metric="logloss")
xgb.fit(X[tr], y[tr])
p_xgb = xgb.predict_proba(X)[:, 1]
preds["xgboost"] = p_xgb
for nm, m in [("calib", ca), ("test", te)]:
    rows.append({"set": nm, **report("XGBoost", y[m], p_xgb[m])})

print("XGBoost done")

res = pd.DataFrame(rows).round(4)

print(res.to_string(index=False))

(ROOT / "docs").mkdir(exist_ok=True)
res.to_csv(ROOT / "docs" / "baseline_results.csv", index=False)
np.savez_compressed(ROOT / "data" / "baseline_preds.npz",
                    y=y, split=split, **preds)
print("Saved results and predictions")