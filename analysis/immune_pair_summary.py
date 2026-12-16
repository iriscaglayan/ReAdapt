"""Summary table for the second cell-type pair (stromal + immune), Supplementary Table S2.
Reads out_immune*, writes results/immune_pair_summary.csv."""
import os, sys
os.makedirs("results/paper_figs", exist_ok=True); os.chdir("results")   # run from the repository root
sys.path.insert(0, "..")
# ---- step 1 ----
import pandas as pd, numpy as np
D = ".."
R = pd.concat([pd.read_csv(f"{D}/{f}/results.csv") for f in ["out_immune", "out_immune_orig0", "out_immune_decontx", "out_immune_decontx_labels"]])
R = R[~R.method.isin(["val_scores", "uncorrected_check"])].drop_duplicates(["seed", "cond", "ref", "method"])
R = R[R.cond.isin(["orig_0", "orig_10", "thin_10"])]
rows = [("ReAdapt, pooled", "pooled", "reg_mix"), ("ReAdapt, opposite", "mismatched", "reg_mix"),
        ("SPLIT, same phase", "matched", "split"), ("SPLIT, pooled", "pooled", "split"), ("SPLIT, opposite", "mismatched", "split"),
        ("Unpenalized, pooled", "pooled", "free_mix"), ("Naive, pooled", "pooled", "reg"), ("Shared, pooled", "pooled", "shared"),
        ("DecontX, labels", "none", "decontx_labels"), ("DecontX, own clusters", "none", "decontx"), ("No correction", "matched", "uncorrected")]
out = []
for name, ref, m in rows:
    s = R[(R.ref == ref) & (R.method == m)]
    g = s.groupby("cond")[["lfc_err", "resid"]].mean()
    out.append(pd.Series({f"{c} {k}": g.loc[c, k] if c in g.index else np.nan for c in ["orig_0", "orig_10", "thin_10"] for k in ["lfc_err", "resid"]}, name=name))
T = pd.DataFrame(out).round(4)
pd.set_option("display.width", 200)
print(T.to_string())
print("seeds per cell:", R.groupby(["cond", "ref", "method"]).seed.nunique().unique())
T.to_csv("immune_pair_summary.csv")
# per-seed ReAdapt pooled vs SPLIT pooled
for c in ["orig_0", "orig_10", "thin_10"]:
    a = R[(R.cond == c) & (R.ref == "pooled") & (R.method == "reg_mix")].set_index("seed").lfc_err
    b = R[(R.cond == c) & (R.ref == "pooled") & (R.method == "split")].set_index("seed").lfc_err
    print(c, "ReAdapt", a.round(4).tolist(), "SPLIT", b.round(4).tolist(), f"reduction {100*(1-a.mean()/b.mean()):.0f}%")

