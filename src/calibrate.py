from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
d = np.load(ROOT / "data" / "baseline_preds.npz", allow_pickle=True)
y, split, p = d["y"], d["split"], d["xgboost"]
ca, te = split == "calib", split == "test"


def logit(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(T, z, yy):
    q = np.clip(sigmoid(z / T), 1e-6, 1 - 1e-6)
    return -np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))


def ece(yy, q, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (q > lo) & (q <= hi)
        if m.any():
            tot += m.mean() * abs(yy[m].mean() - q[m].mean())
    return tot


# temperature scaling: fit T on the calibration set only
z = logit(p)
T = minimize_scalar(lambda t: nll(t, z[ca], y[ca]),
                    bounds=(0.1, 10), method="bounded").x
p_cal = sigmoid(z / T)
print(f"Temperature T = {T:.3f}")
print(f"ECE on test: before {ece(y[te], p[te]):.4f} | after {ece(y[te], p_cal[te]):.4f}")

# reliability diagram on the test set
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "k--", label="perfect")
for q, name in [(p, "before"), (p_cal, "after")]:
    bins = np.linspace(0, 1, 11)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = te & (q > lo) & (q <= hi)
        if m.sum() > 200:
            xs.append(q[m].mean())
            ys.append(y[m].mean())
    ax.plot(xs, ys, "o-", label=name)
ax.set_xlabel("Predicted default probability")
ax.set_ylabel("Actual default rate")
ax.set_title("Reliability diagram (test set)")
ax.legend()
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs" / "reliability.png", dpi=150, bbox_inches="tight")

# risk-coverage: keep only the most confident cases, check accuracy
conf = np.maximum(p_cal, 1 - p_cal)
pred = (p_cal >= 0.5).astype(int)
correct = (pred == y)
idx = np.where(te)[0]
order = idx[np.argsort(-conf[idx])]
covs = np.linspace(0.1, 1.0, 19)
accs = [correct[order[: int(c * len(order))]].mean() for c in covs]
print("\nCoverage -> accuracy on kept cases")
for c, a in zip(covs, accs):
    print(f"{c:.2f} -> {a:.4f}")

fig2, ax2 = plt.subplots(figsize=(6, 4))
ax2.plot(covs, accs, "o-")
ax2.set_xlabel("Coverage (share of cases answered)")
ax2.set_ylabel("Accuracy on answered cases")
ax2.set_title("Risk-coverage curve (test set)")
fig2.savefig(ROOT / "docs" / "risk_coverage.png", dpi=150, bbox_inches="tight")
print("\nSaved plots to docs/")