from pathlib import Path
import json
import numpy as np
import pandas as pd
import trust_engine as te_

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "data" / "loans_clean.parquet")
cats = ["grade", "sub_grade", "home_ownership", "verification_status",
        "purpose", "addr_state"]
df = pd.get_dummies(df, columns=cats, dtype="float32")
y = df["default"].values
split = df["split"].values
X = df.drop(columns=["default", "split", "issue_d", "issue_year"]).astype("float32")
ca = np.where(split == "calib")[0]
te = np.where(split == "test")[0]

# disagreement threshold = 90th percentile on a calibration sample
rng = np.random.default_rng(0)
sub = rng.choice(ca, 100_000, replace=False)
_, dis_c, _ = te_.raw_scores(X.iloc[sub])
thr = float(np.quantile(dis_c, 0.90))
(ROOT / "models" / "trust_params.json").write_text(json.dumps({"dis_thr": thr}))
print(f"Disagreement threshold (90th percentile on calib): {thr:.4f}")

p, dis, dist = te_.raw_scores(X.iloc[te])
yt = y[te]
correct = ((p >= 0.5).astype(int) == yt)


def summarize(name, decision):
    rows = []
    for d in ["ANSWER", "ANSWER WITH CAUTION", "SEND TO HUMAN REVIEW"]:
        m = decision == d
        rows.append({"setup": name, "decision": d, "share": m.mean(),
                     "accuracy": correct[m].mean() if m.any() else np.nan,
                     "default_rate": yt[m].mean() if m.any() else np.nan})
    return rows


dec_full, _, trust = te_.decide(p, dis, dist, thr)
dec_noood, _, _ = te_.decide(p, dis, np.zeros_like(dist), thr)
dec_nodis, _, _ = te_.decide(p, np.zeros_like(dis), dist, thr)
dec_conf, _, _ = te_.decide(p, np.zeros_like(dis), np.zeros_like(dist), thr)

rows = (summarize("Full system", dec_full) + summarize("Without OOD rule", dec_noood)
        + summarize("Without disagreement rule", dec_nodis)
        + summarize("Conformal only", dec_conf))
res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(ROOT / "docs" / "trust_decisions.csv", index=False)

ood = dist > te_.OOD_THR
print(f"\nFlagged as OOD on the test set: {ood.mean():.1%} | "
      f"accuracy flagged {correct[ood].mean():.3f} vs not flagged {correct[~ood].mean():.3f}")
print(f"Average trust score: ANSWER {trust[dec_full == 'ANSWER'].mean():.1f}, "
      f"HUMAN REVIEW {trust[dec_full == 'SEND TO HUMAN REVIEW'].mean():.1f}")
print("Saved docs/trust_decisions.csv and models/trust_params.json")