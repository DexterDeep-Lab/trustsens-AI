from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
d = np.load(ROOT / "data" / "trust_preds.npz", allow_pickle=True)
y, split, p = d["y"], d["split"], d["p"]
ca, te = split == "calib", split == "test"

# nonconformity score = 1 - probability given to the TRUE class
p_true = np.where(y == 1, p, 1 - p)
s_cal = 1 - p_true[ca]
n = ca.sum()

rows = []
for alpha in [0.05, 0.10, 0.20, 0.30]:
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    qhat = np.quantile(s_cal, level, method="higher")

    in1 = (1 - p) <= qhat          # is "default" in the set?
    in0 = p <= qhat                # is "repaid" in the set?
    size = in0.astype(int) + in1.astype(int)
    covered = np.where(y == 1, in1, in0)

    single = (size == 1) & te
    acc_single = (in1[single] == y[single]).mean() if single.any() else np.nan

    rows.append({
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "actual_coverage_test": covered[te].mean(),
        "answered_share": single.sum() / te.sum(),
        "accuracy_when_answered": acc_single,
        "unsure_share": (size == 2)[te].mean(),
        "empty_share": (size == 0)[te].mean(),
    })

res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(ROOT / "docs" / "conformal_results.csv", index=False)
print("\nSaved docs/conformal_results.csv")