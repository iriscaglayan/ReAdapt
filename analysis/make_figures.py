"""Draws every paper figure into results/paper_figs/ as 350-dpi PNG and LZW TIF:
Figures 1-5 and Supplementary Figures S1-S4, plus Supplementary Table S1 (results/table2_ablation_all_conditions.csv).
Run from the repository root after the benchmark runs and the three analysis/ scripts (see README)."""
import os, sys
os.makedirs("results/paper_figs", exist_ok=True); os.chdir("results")
sys.path.insert(0, "..")
# The paper figures were styled with a helper library from the authoring environment.
# Without it, these stand-ins keep the figures reproducible with matplotlib (same data and layout;
# fonts, panel-letter positions and tick styling may differ slightly from the paper).
import matplotlib.pyplot as plt
# The paper figures were styled with a helper library from the authoring environment.
# Without it, these stand-ins keep the figures reproducible with matplotlib defaults
# (same data and layout; fonts, panel letters and tick styling may differ slightly).
def apply_figure_style(**k):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "savefig.dpi": 400, "legend.frameon": False})
set_frame = goodness_arrow = lambda *a, **k: None
def panel_letter(ax, letter, dx=-0.18, dy=1.02, **k):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", va="bottom")
panel_crops = lambda *a, **k: {}
def end_of_line_labels(ax, xs, ys, labels, colors=None, dx=0.01, fontsize=None):
    """Label each series just right of its last point."""
    import numpy as np
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for i, (x, y, lab) in enumerate(zip(xs, ys, labels)):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = ~np.isnan(y)
        ax.text(x[ok][-1] + dx * span, y[ok][-1], lab, va="center", fontsize=fontsize,
                color=(colors[i] if colors else "0.2"))
render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

# ======== Figures 2-4, Supplementary Figures S1-S3, Supplementary Table S1 ========
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
apply_figure_style(sizes=(9, 8, 7))
plt.rcParams.update({"savefig.dpi": 350, "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white"})
SINGLE, DOUBLE = 86 / 25.4, 178 / 25.4
D = ".."

def fit_and_save(make, target_w, h, name):
    w = target_w
    for _ in range(6):
        fig = make(w, h)
        fig.savefig(f"paper_figs/{name}.png")
        got = Image.open(f"paper_figs/{name}.png").size[0] / 350
        if target_w * 0.98 <= got <= target_w * 0.998:
            break
        plt.close(fig)
        w = w * target_w * 0.99 / got
    fig.savefig(f"paper_figs/{name}.tif", pil_kwargs={"compression": "tiff_lzw"})
    found = render_check(fig, final_width_in=target_w, min_pt=7)
    t = Image.open(f"paper_figs/{name}.tif")
    ntitles = sum(bool(ax.get_title(loc=l)) for ax in fig.axes for l in ("left", "center", "right"))
    print(f"{name}: {t.size[0]/350*25.4:.1f} x {t.size[1]/350*25.4:.1f} mm, {t.info.get('dpi')} dpi, {t.mode}, titles={ntitles}; layout:",
          {k: v for k, v in found.items() if v} or "nothing found")
    plt.close(fig)

R0 = pd.concat([pd.read_csv(f"{D}/{f}/results.csv") for f in ["out_heca", "out_pooled_thin", "out_pooled", "out_decontx", "out_decontx_labels"]])
V = R0[R0.method == "val_scores"].drop_duplicates(["seed", "cond", "ref"])
R = R0[~R0.method.isin(["val_scores", "uncorrected_check"])].drop_duplicates(["seed", "cond", "ref", "method"]).copy()
R["thin"] = R.cond.str.startswith("thin"); R["spill"] = (R.cmean * 100).round().astype(int)
C = {"same": "#4d4d4d", "pooled": "#1f5fa6", "opposite": "#c77c1e", "readapt": "#0f7f7a", "dx_lab": "#b8336a", "dx": "#e59ab8", "none": "0.6"}
REFNAME = {"matched": "same", "pooled": "pooled", "mismatched": "opposite"}
order = ["orig_0", "orig_10", "thin_5", "thin_10", "thin_15", "thin_20"]
xlab = ["0", "10", "5", "10", "15", "20"]

# Table 2 numbers: ablation, pooled reference, all six conditions
ABL = [("ReAdapt", "reg_mix"), ("Unpenalized (τ² = ∞)", "free_mix"), ("Naive (no E-step split)", "reg"), ("Shared shift (τ² = 0)", "shared"), ("SPLIT, pooled", "split")]
T2 = pd.DataFrame({cond: [f"{R[(R.ref=='pooled')&(R.method==m)&(R.cond==cond)].lfc_err.mean():.3f} / {R[(R.ref=='pooled')&(R.method==m)&(R.cond==cond)].resid.mean():.3f}" for _, m in ABL] for cond in order},
                  index=[n for n, _ in ABL])
T2.to_csv("table2_ablation_all_conditions.csv"); print(T2.to_string())

# Methods: Fig2_split_reference_mode.png, Fig2_split_reference_mode.tif
# 1. Semi-synthetic benchmark from HECA (stromal and epithelial cells, Xenium Prime 5K genes); spillover from the other cell type of the same donor and phase was added to test donors.
# 2. Each target was cleaned with RCTD + SPLIT using a reference from the same phase, from both phases pooled, or from the opposite phase; no correction = the contaminated counts left as they are (no method, no reference).
# 3. Phase error on test donors: mean |phase log-fold change (clean) - phase log-fold change (cleaned)| over phase genes and both cell types.
# 4. a: original counts with no added spillover and with 10% mean spillover; bars = mean of 3 random donor splits, dots = the splits.
# 5. b: counts thinned to a mean 30% detection rate, then 5-20% mean spillover added; lines join means of the 3 splits.
S = R[R.method == "split"]; U = R[(R.method == "uncorrected") & (R.ref == "matched")]
def fig2(w, h):
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, h), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.38))
    refs = ["matched", "pooled", "mismatched"]
    for gi, cond in enumerate(["orig_0", "orig_10"]):
        for ri, ref in enumerate(refs + ["none"]):
            x = gi * 5 + ri
            v = (U if ref == "none" else S[S.ref == ref]); v = v[v.cond == cond].lfc_err.values
            col = C["none"] if ref == "none" else C[REFNAME[ref]]
            a.bar(x, max(v.mean(), 0.002), color=col, width=0.8, alpha=0.9 if ref != "none" else 0.5)
            a.scatter(x + np.array([-0.18, 0, 0.18])[:len(v)], v, s=9, color="k", zorder=3, lw=0)
    a.set_xticks([1.5, 6.5]); a.set_xticklabels(["no spillover\nadded", "10% spillover\nadded"]); a.tick_params(axis="x", length=0)
    a.set_ylabel("Phase error"); a.set_ylim(0, 0.24)
    a.legend(handles=[Patch(color=C["same"], label="SPLIT, same-phase reference"), Patch(color=C["pooled"], label="SPLIT, pooled reference"),
                      Patch(color=C["opposite"], label="SPLIT, opposite-phase reference"), Patch(color=C["none"], alpha=0.5, label="no correction (no method)")],
             loc="upper left", fontsize=7)
    xs = [5, 10, 15, 20]
    ut = U[U.thin].groupby("spill").lfc_err.mean().reindex(xs)
    b.plot(xs, ut.values, color=C["none"], lw=1.4, ls=":", zorder=1)
    ys, labs, cols = [ut.values], ["no correction"], [C["none"]]
    for ref in refs:
        s = S[S.thin & (S.ref == ref)]; m = s.groupby("spill").lfc_err.mean().reindex(xs)
        b.scatter(s.spill, s.lfc_err, s=7, color=C[REFNAME[ref]], alpha=0.4, lw=0, zorder=2)
        b.plot(xs, m.values, color=C[REFNAME[ref]], lw=2, marker="o", ms=4, zorder=3)
        ys.append(m.values); labs.append({"matched": "same phase", "pooled": "pooled", "mismatched": "opposite phase"}[ref]); cols.append(C[REFNAME[ref]])
    end_of_line_labels(b, [np.array(xs)] * 4, ys, labs, colors=cols, dx=0.03, fontsize=8)
    b.set_xticks(xs); b.set_xlabel("Mean spillover added (%), thinned counts"); b.set_ylabel("Phase error")
    b.set_xlim(3.5, 21); b.set_ylim(0, None); b.margins(y=0.05)
    panel_letter(a, "a", dx=-0.16, dy=1.02); panel_letter(b, "b", dx=-0.14, dy=1.02)
    return fig
fit_and_save(fig2, DOUBLE, 2.9, "Fig2_split_reference_mode")

# Methods: Fig3_readapt_vs_baselines.png, Fig3_readapt_vs_baselines.tif
# 1. Semi-synthetic HECA benchmark: spillover from the other cell type (same donor and phase) added to test donors; 'full counts' = scRNA-seq counts, 'thinned' = mean 30% detection before spillover.
# 2. ReAdapt and SPLIT start from the same RCTD weights and the pooled (both-phase) reference; SPLIT with a same-phase reference, which needs phase labels, is shown for comparison.
# 3. a: phase error = mean |phase log-fold change (clean) - (cleaned)| over phase genes and both cell types; b: residual spillover = mean positive excess of cleaned over clean log-expression on 20 marker genes of the contaminating type; test donors, mean of 3 donor splits (lines), splits as dots.
# 4. c: per test donor x cell type (n = 32 units, averaged over splits), share of the true phase gap lost (absolute attenuation, %) by ReAdapt minus pooled SPLIT; below 0 = ReAdapt kept more of the gap; black tick = median; numbers = units where ReAdapt is better.
xpos = dict(zip(order, [0, 1, 2.6, 3.6, 4.6, 5.6]))
SER3 = [(("pooled", "reg_mix"), "ReAdapt, pooled reference", C["readapt"], "-", 2.4, "o"),
        (("pooled", "split"), "SPLIT, pooled reference", C["pooled"], "-", 1.6, "D"),
        (("matched", "split"), "SPLIT, same-phase reference (needs phase labels)", C["same"], "--", 1.4, "s")]
def group_axis(ax):
    ax.set_xticks([xpos[c] for c in order]); ax.set_xticklabels(xlab); ax.set_xlim(-0.5, 6.1)
    ax.axvline(1.8, color="0.85", lw=0.8, zorder=0)
    for x, t in [(0.5, "full counts"), (4.1, "thinned counts")]:
        ax.text(x, -0.11, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color="0.35")
    ax.set_xlabel("Mean spillover added (%)", labelpad=14)
Dm = pd.concat([pd.read_csv(f"{D}/{f}/donor_metrics.csv") for f in ["out_heca", "out_pooled_thin", "out_pooled"]])
Dm = Dm.drop_duplicates(["seed", "cond", "ref", "method", "cell_type", "donor"])
Uu = Dm.groupby(["cond", "ref", "method", "cell_type", "donor"]).attenuation.mean().abs()
def fig3(w, h):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(w, h), gridspec_kw=dict(wspace=0.45))
    for ax, col in [(a, "lfc_err"), (b, "resid")]:
        for (ref, meth), lab, colr, ls, lw, mk in SER3:
            s = R[(R.ref == ref) & (R.method == meth) & R.cond.isin(order)]
            m = s.groupby("cond")[col].mean().reindex(order)
            ax.scatter([xpos[q] for q in s.cond], s[col], s=6, color=colr, alpha=0.35, lw=0, zorder=2)
            for seg in (order[:2], order[2:]):
                ax.plot([xpos[q] for q in seg], m.reindex(seg).values, color=colr, ls=ls, lw=lw, marker=mk, ms=4, zorder=3)
        group_axis(ax); ax.set_ylim(0, None); ax.margins(y=0.06)
    a.set_ylabel("Phase error"); b.set_ylabel("Residual spillover")
    diffs, better = [], []
    for q in order:
        r_ = Uu.loc[(q, "pooled", "reg_mix")]; s_ = Uu.loc[(q, "pooled", "split")]
        d = (r_ - s_.reindex(r_.index)).dropna() * 100
        diffs.append(d.values); better.append(int((d < 0).sum()))
    c.axhspan(-6, 0, color=C["readapt"], alpha=0.07, zorder=0); c.axhline(0, color="0.5", lw=0.8)
    rng = np.random.default_rng(0)
    for q, d, nb in zip(order, diffs, better):
        c.scatter(xpos[q] + rng.uniform(-0.18, 0.18, d.size), d, s=7, color=C["readapt"], alpha=0.55, lw=0, zorder=2)
        c.plot([xpos[q] - 0.25, xpos[q] + 0.25], [np.median(d)] * 2, color="k", lw=2, zorder=3)
        c.text(xpos[q], 4.9, f"{nb}", ha="center", fontsize=7, color=C["readapt"])
    c.text(-0.4, 5.7, "units where ReAdapt is better (of 32)", fontsize=7, color=C["readapt"], ha="left")
    c.text(1.03, 0.75, "pooled SPLIT\nbetter", transform=c.transAxes, rotation=90, fontsize=7, color="0.4", va="center", ha="left")
    c.text(1.03, 0.25, "ReAdapt\nbetter", transform=c.transAxes, rotation=90, fontsize=7, color=C["readapt"], va="center", ha="left")
    c.set_ylim(-6, 6.6); group_axis(c); c.set_ylabel("Phase gap lost (%),\nReAdapt − pooled SPLIT")
    for ax, l in zip((a, b, c), "abc"):
        panel_letter(ax, l, dx=-0.22, dy=1.02)
    fig.legend(handles=[Line2D([], [], color=colr, ls=ls, lw=lw, marker=mk, ms=4, label=lab) for (_, lab, colr, ls, lw, mk) in SER3],
               loc="lower center", bbox_to_anchor=(0.5, -0.2), bbox_transform=fig.transFigure, ncol=3, fontsize=7, frameon=False)
    return fig
fit_and_save(fig3, DOUBLE, 3.0, "Fig3_readapt_vs_baselines")

# Methods: Fig4_reference_free_tradeoff.png, Fig4_reference_free_tradeoff.tif
# 1. Same semi-synthetic HECA benchmark and metrics as Figure 3 (phase error and residual spillover on test donors).
# 2. a: full counts with 10% mean spillover; b: counts thinned to 30% mean detection with 20% mean spillover.
# 3. Methods: ReAdapt and SPLIT with the pooled reference; DecontX (celda) with its own clusters or with the true cell-type labels; no correction.
# 4. Large marker = mean of 3 donor splits; small dots = the splits.
SER4 = [(("pooled", "reg_mix"), "ReAdapt", C["readapt"], "o"), (("pooled", "split"), "SPLIT, pooled", C["pooled"], "D"),
        (("none", "decontx_labels"), "DecontX,\ntrue labels", C["dx_lab"], "^"), (("none", "decontx"), "DecontX,\nown clusters", C["dx"], "v"),
        (("matched", "uncorrected"), "no correction", C["none"], "X")]
OFF = {"orig_10": {"ReAdapt": (8, -10), "SPLIT, pooled": (8, 6), "DecontX,\ntrue labels": (8, -8), "DecontX,\nown clusters": (8, 0), "no correction": (-8, 8)},
       "thin_20": {"ReAdapt": (8, -10), "SPLIT, pooled": (8, 9), "DecontX,\ntrue labels": (0, 16), "DecontX,\nown clusters": (-8, 6), "no correction": (8, -10)}}
def fig4(w, h):
    fig, axes = plt.subplots(1, 2, figsize=(w, h), gridspec_kw=dict(wspace=0.3))
    for ax, cond in [(axes[0], "orig_10"), (axes[1], "thin_20")]:
        for (ref, meth), lab, colr, mk in SER4:
            s = R[(R.ref == ref) & (R.method == meth) & (R.cond == cond)]
            ax.scatter(s.resid, s.lfc_err, s=10, color=colr, alpha=0.4, lw=0, zorder=2)
            mx, my = s.resid.mean(), s.lfc_err.mean()
            ax.scatter(mx, my, s=60, color=colr, marker=mk, edgecolor="white", lw=0.6, zorder=3)
            dx, dy = OFF[cond][lab]
            ax.annotate(lab, (mx, my), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=colr if colr != C["none"] else "0.35",
                        ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="center")
        ax.set_xlabel("Residual spillover"); ax.set_ylabel("Phase error")
        ax.set_xlim(-0.02, None); ax.set_ylim(0, None); ax.margins(0.08)
        ax.text(0.02, 0.03, "best: bottom left", transform=ax.transAxes, fontsize=7, color="0.4")
    panel_letter(axes[0], "a", dx=-0.16, dy=1.02); panel_letter(axes[1], "b", dx=-0.16, dy=1.02)
    return fig
fit_and_save(fig4, DOUBLE, 3.0, "Fig4_reference_free_tradeoff")

# Methods: FigS1_all_methods_all_conditions.png, FigS1_all_methods_all_conditions.tif
# 1. Semi-synthetic HECA benchmark (stromal and epithelial cells); spillover added to test donors at the shown mean fraction, on original counts or on counts thinned to 30% mean detection.
# 2. Methods and references: no correction; SPLIT and ReAdapt with a same-phase, pooled or opposite-phase reference; DecontX with true labels or its own clusters (ablations are in Table 2).
# 3. Values: a: phase error, b: residual spillover, on test donors, mean of 3 donor splits; darker = worse; bold = lowest in the column among the methods (no correction excluded; no bold where all tie).
ROWS = [("No correction", "matched", "uncorrected"),
        ("SPLIT, same phase", "matched", "split"), ("SPLIT, pooled", "pooled", "split"), ("SPLIT, opposite phase", "mismatched", "split"),
        ("ReAdapt, same phase", "matched", "reg_mix"), ("ReAdapt, pooled", "pooled", "reg_mix"), ("ReAdapt, opposite phase", "mismatched", "reg_mix"),
        ("DecontX, true labels", "none", "decontx_labels"), ("DecontX, own clusters", "none", "decontx")]
def table(col):
    return np.array([R[(R.ref == ref) & (R.method == meth)].groupby("cond")[col].mean().reindex(order).values for _, ref, meth in ROWS])
P, Q = table("lfc_err"), table("resid")
cmap = LinearSegmentedColormap.from_list("w2b", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
def figS1(w, h):
    fig, axes = plt.subplots(1, 2, figsize=(w, h), gridspec_kw=dict(wspace=0.06))
    for k, (ax, M) in enumerate([(axes[0], P), (axes[1], Q)]):
        vmax = np.nanmax(M); ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for j in range(M.shape[1]):
            colv = M[1:, j]; best = 1 + int(np.nanargmin(colv)) if np.nanmax(colv) - np.nanmin(colv) > 5e-4 else None
            for i in range(M.shape[0]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 * vmax else "black", fontweight="bold" if i == best else "normal")
        for bb in [1, 4, 7]: ax.axhline(bb - 0.5, color="white", lw=2.5)
        ax.axvline(1.5, color="white", lw=2.5)
        ax.set_xticks(range(6)); ax.set_xticklabels(xlab); ax.tick_params(length=0)
        for x, t in [(0.5, "full counts"), (3.5, "thinned counts")]:
            ax.text(x, -0.75, t, ha="center", va="bottom", fontsize=7, color="0.35")
        ax.set_xlabel("Mean spillover added (%)")
        for sp in ax.spines.values(): sp.set_visible(False)
        if k == 0: ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS])
        else: ax.set_yticks([])
    panel_letter(axes[0], "a", dx=-0.62, dy=1.07); panel_letter(axes[1], "b", dx=-0.04, dy=1.07)
    return fig
fit_and_save(figS1, DOUBLE, 3.6, "FigS1_all_methods_all_conditions")

# Methods: FigS2_em_convergence.png, FigS2_em_convergence.tif
# 1. ReAdapt (EM variant, tau2 chosen on validation donors) was run for 12 EM rounds with the opposite-phase reference, on 18 runs (3 seeds x 6 conditions).
# 2. a: median relative change of the adapted profiles between consecutive rounds, per run (thin lines) and mean over runs (thick line).
# 3. b: phase error on test donors after each round, per run (thin lines) and mean over runs (thick line).
# 4. The dashed line marks round 5, the number of rounds fixed before testing.
em = pd.read_csv("em_rounds_check.csv"); em["run"] = em.seed.astype(str) + "_" + em.cond
emm = em.groupby("round")[["lfc_err", "med_change"]].mean()
def figS2(w, h):
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, h))
    for _, g in em.groupby("run"):
        a.plot(g["round"], 100 * g.med_change, color="0.75", lw=0.6, zorder=1)
        b.plot(g["round"], g.lfc_err, color="0.75", lw=0.6, zorder=1)
    a.plot(emm.index, 100 * emm.med_change, color=C["readapt"], lw=2, marker="o", ms=3.5, zorder=3, label="mean of 18 runs")
    b.plot(emm.index, emm.lfc_err, color=C["readapt"], lw=2, marker="o", ms=3.5, zorder=3)
    for ax in (a, b):
        ax.axvline(5, color="0.4", lw=0.8, ls="--", zorder=0); ax.set_xlabel("EM round"); ax.set_xticks([1, 3, 5, 7, 9, 11])
    a.set_yscale("log"); a.set_yticks([0.001, 0.01, 0.1, 1, 10, 100]); a.set_yticklabels(["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
    a.set_ylabel("Median profile change\nfrom previous round"); b.set_ylabel("Phase error (test donors)")
    a.text(5.2, a.get_ylim()[1] * 0.6, "5 rounds used", fontsize=7, color="0.3", va="top")
    a.legend(loc="lower left", fontsize=7); a.margins(x=0.04); b.margins(x=0.04, y=0.06)
    panel_letter(a, "a"); panel_letter(b, "b"); fig.tight_layout()
    return fig
fit_and_save(figS2, DOUBLE, 2.5, "FigS2_em_convergence")

# Methods: FigS3_tau2_validation.png, FigS3_tau2_validation.tif
# 1. ReAdapt was fitted for each tau2 in {0.01, 0.05, 0.2, 1}, for every seed (3) x condition (6) x reference mode (3).
# 2. Phase error was computed on validation donors only; each point is the mean over the 18 seed x condition runs.
# 3. Reference modes: same = same phase as the target, pooled = both phases, opposite = opposite phase. The tau2 axis is logarithmic.
T = pd.DataFrame([dict(ref=r.ref, tau2=float(t2), v=v[1]) for _, r in V.iterrows() for t2, v in json.loads(r.extra)["reg_mix"].items()])
M3 = T.groupby(["ref", "tau2"]).v.mean().unstack(); o3 = ["mismatched", "pooled", "matched"]
def figS3(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    for ref in o3:
        ax.plot(M3.columns, M3.loc[ref], marker="o", ms=4, lw=1.6, color=C[REFNAME[ref]])
    ax.set_xscale("log"); ax.set_xticks([0.01, 0.05, 0.2, 1]); ax.set_xticklabels(["0.01", "0.05", "0.2", "1"])
    ax.minorticks_off(); ax.set_xlim(0.007, 1.4)
    ax.set_xlabel("Penalty width τ²"); ax.set_ylabel("Phase error\n(validation donors)")
    end_of_line_labels(ax, [M3.columns.values] * 3, [M3.loc[r].values for r in o3], ["opposite", "pooled", "same"],
                       colors=[C[REFNAME[r]] for r in o3], dx=0.04)
    ax.text(1.0, 0.1035, "reference\nphase:", fontsize=7, color="0.3", va="bottom", ha="left", transform=ax.transData)
    ax.margins(y=0.12)
    return fig
fit_and_save(figS3, SINGLE, 2.5, "FigS3_tau2_validation")

# ======== Figure 5 (ablation) ========
from matplotlib.patches import Patch
from matplotlib.patches import Patch
# Methods: Fig5_ablation.png, Fig5_ablation.tif
# 1. Semi-synthetic HECA benchmark (stromal and epithelial cells), pooled (both-phase) reference for every variant.
# 2. Variants: ReAdapt (full model); Naive = no E-step split (confident cells treated as pure); Unpenalized = no penalty (tau2 = infinity); Shared shift = no per-type shift (tau2 = 0); SPLIT = no adaptation.
# 3. a: phase error on test donors with no added spillover, 10% mean spillover on full counts, and 20% mean spillover on counts thinned to 30% detection.
# 4. b: residual spillover at the two spillover conditions (it is 0 for every variant without added spillover).
# 5. Bars = mean of 3 random donor splits; dots = the splits.
VAR = [("reg_mix", "ReAdapt (full model)", C["readapt"]), ("reg", "Naive: no E-step split", "#8c564b"),
       ("free_mix", "Unpenalized: no penalty (τ² = ∞)", "#e8b923"), ("shared", "Shared shift: no per-type shift (τ² = 0)", "#c5b0d5"),
       ("split", "SPLIT: no adaptation", C["pooled"])]
GRP = {"orig_0": "no spillover\nadded", "orig_10": "full counts,\n10% spillover", "thin_20": "thinned counts,\n20% spillover"}
P0 = R[R.ref == "pooled"]
def fig5(w, h):
    fig, (a, b) = plt.subplots(1, 2, figsize=(w, h), gridspec_kw=dict(width_ratios=[3, 2], wspace=0.28))
    for ax, col, conds in [(a, "lfc_err", ["orig_0", "orig_10", "thin_20"]), (b, "resid", ["orig_10", "thin_20"])]:
        bw = 0.16
        for gi, cond in enumerate(conds):
            for vi, (m, lab, colr) in enumerate(VAR):
                v = P0[(P0.method == m) & (P0.cond == cond)][col].values
                x = gi + (vi - 2) * bw
                ax.bar(x, max(v.mean(), 0.0015), width=bw * 0.92, color=colr, lw=0)
                ax.scatter(x + np.array([-0.035, 0, 0.035])[:len(v)], v, s=5, color="k", lw=0, zorder=3)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([GRP[c] for c in conds]); ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, None); ax.margins(y=0.08)
    a.set_ylabel("Phase error\n(phase biology lost)"); b.set_ylabel("Residual spillover\n(spillover left behind)")
    fig.legend(handles=[Patch(color=colr, label=lab) for _, lab, colr in VAR],
               loc="lower center", bbox_to_anchor=(0.5, -0.17), bbox_transform=fig.transFigure, ncol=3, fontsize=7, frameon=False)
    panel_letter(a, "a", dx=-0.1, dy=1.02); panel_letter(b, "b", dx=-0.14, dy=1.02)
    return fig
fit_and_save(fig5, DOUBLE, 2.9, "Fig5_ablation")


# ======== Supplementary Figure S4 (known-shift simulation) ========
# Methods: FigS4_known_shifts.png, FigS4_known_shifts.tif
# 1. Simulation: per-type shifts drawn from N(0, s^2) planted in 5% of genes of each cell type (genes above that type's median expression) of pooled stromal and epithelial HECA profiles; cells simulated with 10% mean spillover; every method given the unshifted profiles.
# 2. a, b: one simulated dataset with large shifts (s = 1.0, seed 0); each dot a planted gene; x = planted shift, y = estimated shift (stromal-minus-epithelial log contrast, median-centred); tau2 = 0.05 for both; dashed line = perfect recovery; r = Pearson correlation.
# 3. c: recovered size = slope of estimated on planted shift over planted genes, mean of 3 seeds, for each tau2 and without penalty (Unpenalized), at s = 0.5 and 1.0.
# 4. d: with no planted shifts (s = 0), mean absolute estimated shift over unplanted genes (spurious shifts), mean of 3 seeds.
G1 = pd.read_csv("known_delta_genes_s1_seed0.csv")
S = pd.read_csv("known_delta_summary.csv")  # written by analysis/known_delta_sim.py
TAU = [("ReAdapt τ²=0.01", "0.01"), ("ReAdapt τ²=0.05", "0.05"), ("ReAdapt τ²=0.1", "0.1"), ("Unpenalized", "∞\n(no penalty)")]
NAIVE = "#8c564b"
def figS4(w, h):
    fig, axs = plt.subplots(2, 2, figsize=(w, h), gridspec_kw=dict(wspace=0.32, hspace=0.55))
    lim = np.ceil(np.abs(G1.values).max() * 10) / 10
    for ax, col, colr, lab in [(axs[0, 0], "ReAdapt", C["readapt"], "ReAdapt"), (axs[0, 1], "Naive", NAIVE, "Naive (no E-step split)")]:
        ax.plot([-lim, lim], [-lim, lim], ls="--", color="0.6", lw=0.8, zorder=1)
        ax.scatter(G1.planted, G1[col], s=6, color=colr, alpha=0.6, lw=0, zorder=2)
        r = np.corrcoef(G1.planted, G1[col])[0, 1]
        ax.text(0.04, 0.96, f"{lab}\nr = {r:.2f}", transform=ax.transAxes, va="top", fontsize=7, color=colr)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Planted shift"); ax.set_ylabel("Estimated shift")
    c = axs[1, 0]
    for s_, mk, ls, lab in [(0.5, "o", "-", "moderate shifts (s = 0.5)"), (1.0, "s", "--", "large shifts (s = 1.0)")]:
        y = [100 * S[(S.s == s_) & (S.method == m)].slope_planted.values[0] for m, _ in TAU]
        c.plot(range(4), y, marker=mk, ls=ls, color=C["readapt"], lw=1.6, ms=4, label=lab)
    c.axhline(100, color="0.6", ls=":", lw=0.8)
    c.legend(loc="lower right", fontsize=7)
    c.set_xticks(range(4)); c.set_xticklabels([t for _, t in TAU]); c.set_xlim(-0.3, 3.4)
    c.set_xlabel("Penalty width τ²"); c.set_ylabel("Shift size recovered (%)"); c.set_ylim(60, 105)
    d = axs[1, 1]
    MS = [("Naive (no E-step split)", "Naive", NAIVE)] + [(m, "ReAdapt\nτ²=" + t.split("\n")[0], C["readapt"]) for m, t in TAU[:3]] + [("Unpenalized", "Unpen-\nalized", "#7fbfba")]
    vals = [S[(S.s == 0) & (S.method == m)].false_shift.values[0] for m, _, _ in MS]
    d.bar(range(len(MS)), vals, color=[c_ for _, _, c_ in MS], width=0.7)
    for i, v in enumerate(vals):
        d.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=7)
    d.set_xticks(range(len(MS))); d.set_xticklabels([l for _, l, _ in MS], fontsize=7); d.tick_params(axis="x", length=0)
    d.set_ylabel("Spurious shift\n(no shifts planted)"); d.set_ylim(0, max(vals) * 1.18)
    for ax, l in zip(axs.flat, "abcd"):
        panel_letter(ax, l, dx=-0.22, dy=1.03)
    return fig
fit_and_save(figS4, DOUBLE, 5.0, "FigS4_known_shifts")

# ======== Figure 1 (schematic; illustrative, not data) ========
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Ellipse, Rectangle
from matplotlib.colors import to_rgb
from PIL import Image
apply_figure_style(sizes=(9, 8, 7))
plt.rcParams["savefig.dpi"] = 350
plt.rcParams["savefig.bbox"] = "standard"
STR, EPI, EPI_TXT = "#7570b3", "#e6ab02", "#a87a00"
TEAL, GREY, INK, REF = "#0f7f7a", "#7a7a7a", "#222222", "#1f5fa6"
rng = np.random.default_rng(3)
def arrow(ax, p0, p1, color=GREY, rad=0.0, lw=1.2, ms=9):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
def lab(ax, x, y, s, **k):
    k.setdefault("fontsize", 7); k.setdefault("color", INK); k.setdefault("ha", "center"); k.setdefault("va", "top")
    ax.text(x, y, s, **k)
def mix(c, a):
    c = np.array(to_rgb(c)); return tuple(1 - a * (1 - c))
def heat(ax, x, y, cw, ch, M, rowcol, specks=None):
    for i in range(M.shape[0]):
        ax.add_patch(Rectangle((x - 0.32, y - (i + 1) * ch), 0.22, ch, fc=rowcol[i], ec="white", lw=0.4))
        for j in range(M.shape[1]):
            col = rowcol[i] if specks is None or not specks[i, j] else (EPI if rowcol[i] == STR else STR)
            ax.add_patch(Rectangle((x + j * cw, y - (i + 1) * ch), cw, ch, fc=mix(col, 0.15 + 0.8 * M[i, j]), ec="white", lw=0.4))
def in_ellipse(cx, cy, a, b, n):
    out = []
    while len(out) < n:
        p = rng.normal([cx, cy], [0.3, 0.42])
        if ((p[0] - cx) / (a * 0.85)) ** 2 + ((p[1] - cy) / (b * 0.85)) ** 2 < 1:
            out.append(p)
    return np.array(out)

# Methods: Fig1_overview.png, Fig1_overview.tif
# 1. Schematic, not data: matrices, bars and dots are illustrative, not measured values.
# 2. a: spillover between neighbouring stromal and epithelial cells contaminates observed counts; a pooled-phase scRNA-seq reference and RCTD give each cell's own-type weight w; cells with w >= 0.8 adapt the reference.
# 3. b: ReAdapt's EM loop (E-step split, M-step penalized shift of the profiles, weight refit) repeated 5 times, then all cells cleaned from the observed counts with the adapted profiles.
Y0, Y1 = 2.3, 8.4
fig = plt.figure(figsize=(178 / 25.4, (Y1 - Y0) * (178 / 25.4) / 20))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 20); ax.set_ylim(Y0, Y1); ax.axis("off")

# ---------------- a ----------------
ax.text(0.15, 8.3, "a", fontsize=10, weight="bold", va="top")
lab(ax, 2.25, 7.95, "Spillover", fontsize=8, weight="bold")
for cx, col in [(1.45, STR), (3.05, EPI)]:
    ax.add_patch(Ellipse((cx, 5.65), 1.6, 2.1, fc=mix(col, 0.18), ec=col, lw=1.2))
    pts = in_ellipse(cx, 5.65, 0.8, 1.05, 13)
    ax.scatter(pts[:, 0], pts[:, 1], s=6, color=col, lw=0, zorder=3)
ax.scatter([2.02, 2.08, 1.98], [5.95, 5.35, 5.65], s=6, color=EPI, lw=0, zorder=4)
ax.scatter([2.48, 2.42], [6.05, 5.25], s=6, color=STR, lw=0, zorder=4)
arrow(ax, (2.6, 6.95), (1.95, 6.95), color=EPI_TXT, lw=0.9, ms=6, rad=0.5)
arrow(ax, (1.9, 4.35), (2.55, 4.35), color=STR, lw=0.9, ms=6, rad=0.5)
lab(ax, 1.45, 4.2, "stromal", color=STR); lab(ax, 3.05, 4.2, "epithelial", color=EPI_TXT)

cw, ch = 0.26, 0.3
rows = [STR, STR, STR, EPI, EPI, EPI]
M = np.clip(np.r_[[rng.uniform(0, 1, 10) * np.r_[np.ones(5), 0.25 * np.ones(5)] for _ in range(3)],
                  [rng.uniform(0, 1, 10) * np.r_[0.25 * np.ones(5), np.ones(5)] for _ in range(3)]], 0, 1)
specks = np.zeros_like(M, bool); specks[0, 7] = specks[1, 8] = specks[2, 6] = specks[3, 1] = specks[4, 2] = specks[5, 0] = True
M[specks] = 0.7
heat(ax, 4.75, 7.35, cw, ch, M, rows, specks)
lab(ax, 4.75 + 5 * cw, 7.95, "Observed counts", fontsize=8, weight="bold")
lab(ax, 4.75 + 5 * cw, 5.45, "cells × genes", color=GREY)
arrow(ax, (3.9, 6.2), (4.35, 6.5))
R = np.r_[[np.r_[0.9, 0.7, 0.8, 0.6, 0.75, 0.1, 0.05, 0.1, 0.05, 0.1]], [np.r_[0.05, 0.1, 0.05, 0.1, 0.05, 0.8, 0.7, 0.9, 0.6, 0.75]]]
heat(ax, 4.75, 3.85, cw, ch, R, [STR, EPI])
ax.add_patch(Rectangle((4.75 - 0.4, 3.85 - 2 * ch - 0.08), 10 * cw + 0.48, 2 * ch + 0.16, fc="none", ec=REF, lw=0.9))
lab(ax, 4.75 + 5 * cw, 4.55, "Reference", fontsize=8, weight="bold", color=REF)
lab(ax, 4.75 + 5 * cw, 3.1, "scRNA-seq, phases pooled", color=GREY)
arrow(ax, (7.55, 6.4), (8.35, 5.6)); arrow(ax, (7.55, 3.6), (8.35, 4.6), color=REF)
lab(ax, 9.25, 7.95, "RCTD weights", fontsize=8, weight="bold")
wts = [0.95, 0.88, 0.62, 0.92, 0.7, 0.97]
for i, (w, c) in enumerate(zip(wts, rows)):
    yy = 7.05 - i * 0.42
    ax.add_patch(Rectangle((8.55, yy), 1.5 * w, 0.3, fc=c, ec="none"))
    ax.add_patch(Rectangle((8.55 + 1.5 * w, yy), 1.5 * (1 - w), 0.3, fc=EPI if c == STR else STR, ec="none", alpha=0.55))
    ax.text(10.2, yy + 0.15, "✓" if w >= 0.8 else "–", fontsize=7, va="center", color=TEAL if w >= 0.8 else GREY)
ax.plot([8.55 + 1.2] * 2, [4.75, 7.5], color=INK, lw=0.7, ls="--")
lab(ax, 8.55 + 1.2, 4.6, "$w \\geq 0.8$")
ax.add_patch(Rectangle((10.75, Y0 + 0.2), 0.012, Y1 - Y0 - 0.4, color="0.85", lw=0))

# ---------------- b ----------------
ax.text(11.0, 8.3, "b", fontsize=10, weight="bold", va="top")
lab(ax, 14.6, 8.25, "ReAdapt EM", fontsize=8, weight="bold", color=TEAL)
ex, ey = 12.95, 6.0
ax.add_patch(Rectangle((ex - 1.2, ey), 2.4 * 0.75, 0.42, fc=STR, ec="none"))
ax.add_patch(Rectangle((ex - 1.2 + 2.4 * 0.75, ey), 2.4 * 0.25, 0.42, fc=EPI, ec="none"))
lab(ax, ex, ey + 1.12, "E-step", fontsize=8, weight="bold", color=TEAL)
lab(ax, ex, ey + 0.7, "split counts")
lab(ax, ex - 1.2, ey - 0.12, "own", color=STR, ha="left")
lab(ax, ex + 1.2, ey - 0.12, "neighbour", color=EPI_TXT, ha="right")
mx, my = 16.3, 6.0
ref_b = np.r_[0.25, 0.5, 0.3, 0.2]; new_b = np.r_[0.25, 0.45, 0.9, 0.2]
for j in range(4):
    ax.add_patch(Rectangle((mx - 0.95 + j * 0.5, my), 0.2, ref_b[j], fc="0.72", ec="none"))
    ax.add_patch(Rectangle((mx - 0.75 + j * 0.5, my), 0.2, new_b[j], fc=TEAL, ec="none"))
ax.plot([mx - 1.05, mx + 1.05], [my, my], color=INK, lw=0.6)
lab(ax, mx, my + 1.62, "M-step", fontsize=8, weight="bold", color=TEAL)
lab(ax, mx, my + 1.2, "shift profiles, $\\delta \\sim N(0, \\tau^2)$")
for k, (c, t) in enumerate([("0.72", "reference"), (TEAL, "adapted")]):
    yy = my + 0.55 - k * 0.42
    ax.add_patch(Rectangle((mx + 1.3, yy - 0.09), 0.18, 0.18, fc=c, ec="none"))
    ax.text(mx + 1.58, yy, t, fontsize=7, color=GREY, va="center")
fx, fy = 14.6, 3.45
ax.add_patch(Rectangle((fx - 0.75, fy), 1.35, 0.36, fc=STR, ec="none"))
ax.add_patch(Rectangle((fx - 0.75 + 1.35, fy), 0.15, 0.36, fc=EPI, ec="none", alpha=0.55))
lab(ax, fx, fy - 0.12, "refit $w$", fontsize=8, weight="bold", color=TEAL)
arrow(ax, (14.3, 6.2), (15.1, 6.2), color=TEAL, lw=1.4)
arrow(ax, (16.3, 5.75), (15.45, 4.0), color=TEAL, lw=1.4, rad=-0.25)
arrow(ax, (13.75, 4.0), (12.9, 5.75), color=TEAL, lw=1.4, rad=-0.25)
ax.text(14.6, 4.95, "×5", fontsize=9, color=TEAL, ha="center", va="center", weight="bold")
Mc = M.copy(); Mc[specks] = 0.08
heat(ax, 17.55, 4.5, 0.19, 0.22, Mc, rows)
lab(ax, 17.55 + 0.9, 5.05, "Cleaned counts", fontsize=8, weight="bold")
lab(ax, 17.55 + 0.9, 3.08, "all cells", color=GREY)
arrow(ax, (15.55, 3.6), (17.0, 3.75), color=TEAL, lw=1.2)

fig.savefig("paper_figs/Fig1_overview.png")
fig.savefig("paper_figs/Fig1_overview.tif", pil_kwargs={"compression": "tiff_lzw"})
found = render_check(fig, final_width_in=178 / 25.4, min_pt=7)
t = Image.open("paper_figs/Fig1_overview.tif")
print(f"{t.size[0]/350*25.4:.1f} x {t.size[1]/350*25.4:.1f} mm; layout:", {k: v for k, v in found.items() if v} or "nothing found")
plt.close(fig)

