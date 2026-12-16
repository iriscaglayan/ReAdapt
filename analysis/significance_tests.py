"""Paired tests of ReAdapt against SPLIT (Results 3.3, Methods 2.7).
Quantity tested: |attenuation| (%, share of the true phase gap lost), per test donor x cell type, averaged over
the donor splits in which the donor was tested. Two analyses:
  unit level  : 32 donor x cell-type units (cell types of one donor are not independent; approximate)
  donor level : the paired difference averaged over the two cell types of each donor (16 donors; primary analysis)
Two-sided paired Wilcoxon signed-rank tests, Holm correction across the six conditions within each comparison.
Writes results/significance_tests.csv. Run from the repository root."""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
os.makedirs("results", exist_ok=True)
Dm = pd.concat([pd.read_csv(f"{f}/donor_metrics.csv") for f in ["out_heca", "out_pooled_thin", "out_pooled"]])
Dm = Dm.drop_duplicates(["seed", "cond", "ref", "method", "cell_type", "donor"])
U = Dm.groupby(["cond", "ref", "method", "cell_type", "donor"]).attenuation.mean().abs() * 100

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

rows = []
for family, ref_r, ref_s in [("ReAdapt vs pooled SPLIT (pooled reference)", "pooled", "pooled"),
                             ("ReAdapt vs opposite-phase SPLIT (same reference)", "mismatched", "mismatched")]:
    for level in ["donor", "unit"]:
        fam = []
        for cond in ["orig_0", "orig_10", "thin_5", "thin_10", "thin_15", "thin_20"]:
            ra = U.loc[(cond, ref_r, "reg_mix")]; sb = U.loc[(cond, ref_s, "split")].reindex(ra.index)
            d = (ra - sb).dropna()
            if level == "donor":
                d = d.groupby(level="donor").mean()
            nb = int((d < 0).sum())
            fam.append(dict(condition=cond, comparison=family, level=level, n=len(d), readapt_better=nb,
                            median_diff_pct=round(float(np.median(d)), 2), wilcoxon_p=float(wilcoxon(d.values).pvalue),
                            sign_test_p=float(binomtest(nb, len(d)).pvalue)))
        for r, a in zip(fam, holm([r["wilcoxon_p"] for r in fam])):
            r["wilcoxon_p_holm"] = float(a)
        rows += fam
T = pd.DataFrame(rows)
for c in ["wilcoxon_p", "wilcoxon_p_holm", "sign_test_p"]:
    T[c] = T[c].map(lambda p: f"{p:.1e}")
T.to_csv("results/significance_tests.csv", index=False)
pd.set_option("display.width", 220); print(T.to_string(index=False))
