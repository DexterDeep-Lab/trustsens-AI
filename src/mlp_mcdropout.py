from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score

torch.manual_seed(0)
np.random.seed(0)
ROOT = Path(__file__).resolve().parent.parent

df = pd.read_parquet(ROOT / "data" / "loans_clean.parquet")
cats = ["grade", "sub_grade", "home_ownership", "verification_status",
        "purpose", "addr_state"]
df = pd.get_dummies(df, columns=cats, dtype="float32")
y = df["default"].values.astype("float32")
split = df["split"].values
X = df.drop(columns=["default", "split", "issue_d", "issue_year"]).astype("float32")
tr, ca, te = split == "train", split == "calib", split == "test"

# fill blanks with train medians, then standardize using train statistics
med = X[tr].median().values.astype("float32")
arr = X.to_numpy()
del df, X
arr = np.where(np.isnan(arr), med, arr).astype("float32")
mu, sd = arr[tr].mean(0), arr[tr].std(0)
sd[sd == 0] = 1
arr = ((arr - mu) / sd).astype("float32")

Xt = torch.from_numpy(arr)
yt = torch.from_numpy(y)
d = arr.shape[1]
print("Features:", d)

net = nn.Sequential(
    nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 1),
)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()


def predict(idx, stochastic=False, bs=50_000):
    net.train() if stochastic else net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            out.append(torch.sigmoid(net(Xt[b]).squeeze(1)).numpy())
    return np.concatenate(out)


def ece(yy, q, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (q > lo) & (q <= hi)
        if m.any():
            tot += m.mean() * abs(yy[m].mean() - q[m].mean())
    return tot


tr_idx = np.where(tr)[0]
ca_idx, te_idx = np.where(ca)[0], np.where(te)[0]
best_auc, best_state = 0, None

for epoch in range(6):
    net.train()
    perm = np.random.permutation(tr_idx)
    for i in range(0, len(perm), 2048):
        b = perm[i:i + 2048]
        opt.zero_grad()
        loss = loss_fn(net(Xt[b]).squeeze(1), yt[b])
        loss.backward()
        opt.step()
    auc = roc_auc_score(y[ca_idx], predict(ca_idx))
    print(f"Epoch {epoch + 1}/6 | calib AUROC {auc:.4f}")
    if auc > best_auc:
        best_auc = auc
        best_state = {k: v.clone() for k, v in net.state_dict().items()}

net.load_state_dict(best_state)
(ROOT / "models").mkdir(exist_ok=True)

# MC Dropout: 30 random passes with dropout ON
T_PASSES = 30
rows, saved = [], {}
for name, idx in [("calib", ca_idx), ("test", te_idx)]:
    p_det = predict(idx)
    passes = np.stack([predict(idx, stochastic=True) for _ in range(T_PASSES)])
    p_mc, p_std = passes.mean(0), passes.std(0)
    for label, p in [("MLP (single pass)", p_det), ("MLP + MC Dropout", p_mc)]:
        rows.append({"set": name, "model": label,
                     "accuracy": accuracy_score(y[idx], p >= 0.5),
                     "auroc": roc_auc_score(y[idx], p),
                     "ece": ece(y[idx], p)})
    saved[f"{name}_idx"], saved[f"{name}_p"], saved[f"{name}_std"] = idx, p_mc, p_std
    # does MC uncertainty flag wrong predictions?
    wrong = ((p_mc >= 0.5) != y[idx]).astype(int)
    print(f"{name}: AUROC of MC std for detecting errors = "
          f"{roc_auc_score(wrong, p_std):.4f}")

res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(ROOT / "docs" / "mlp_results.csv", index=False)
np.savez_compressed(ROOT / "data" / "mlp_preds.npz", **saved)
print("Saved results, model and predictions")