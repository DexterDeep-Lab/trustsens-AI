from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
b = np.load(ROOT / "data" / "baseline_preds.npz", allow_pickle=True)
t = np.load(ROOT / "data" / "trust_preds.npz", allow_pickle=True)
m = np.load(ROOT / "data" / "mlp_preds.npz", allow_pickle=True)

y, split = b["y"], b["split"]
ca, te = split == "calib", split == "test"
n = len(y)

p_xgb, p_ens, trust = b["xgboost"], t["p"], t["trust"]
p_mlp = np.zeros(n)
p_mlp[m["calib_idx"]] = m["calib_p"]
p_mlp[m["test_idx"]] = m["test_p"]


def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibrate(p):
    def nll(T):
        q = np.clip(sigmoid(logit(p[ca]) / T), 1e-6, 1 - 1e-6)
        return -np.mean(y[ca] * np.log(q) + (1 - y[ca]) * np.log(1 - q))
    T = minimize_scalar(nll, bounds=(0.1, 10), method="bounded").x
    return sigmoid(logit(p) / T)


def ece(yy, q, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (q > lo) & (q <= hi)
        if mk.any():
            tot += mk.mean() * abs(yy[mk].mean() - q[mk].mean())
    return tot


def row(name, p, score=None):
    conf = np.maximum(p, 1 - p) if score is None else score
    wrong = ((p >= 0.5) != y).astype(int)
    idx = np.where(te)[0]
    order = idx[np.argsort(-conf[idx])]
    out = {
        "setup": name,
        "AUROC (default)": roc_auc_score(y[te], p[te]),
        "ECE": ece(y[te], p[te]),
        "error-detection AUROC": roc_auc_score(wrong[te], -conf[te]),
    }
    for c in (0.5, 0.8):
        out[f"acc @ {int(c * 100)}% coverage"] = (1 - wrong[order[: int(c * len(order))]]).mean()
    return out


p_mlp_cal = calibrate(p_mlp)
p_blend = calibrate((p_ens + p_mlp_cal) / 2)

rows = [
    row("1. XGBoost (raw)", p_xgb),
    row("2. + temperature scaling", calibrate(p_xgb)),
    row("3. + 3-model ensemble", p_ens),
    row("4. MLP + MC Dropout (calibrated)", p_mlp_cal),
    row("5. Ensemble + MLP blend (calibrated)", p_blend),
    row("6. Ensemble + learned trust score", p_ens, score=trust),
]
res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(ROOT / "docs" / "ablation.csv", index=False)
print("\nSaved docs/ablation.csv")