#!/usr/bin/env python
"""Figures S2 and S4: every metric of the seven embryo tasks, for Devo and 15 other methods.

One file with one block per task. Figure S2 is the blocks of Tasks 1 and 2 (16 metrics each: 8 for one-step
prediction, 8 for rollout, "Iter"); Figure S4 is the blocks of Tasks 3 to 7.

A bar is the mean over the data points of the metric and the error bar is the s.e.m. A bar with 2 to 10 data
points also shows every data point as a dot. A method without a value for a metric has no bar. The number in
a panel title is the score of real target cells ("Data ceiling" in the score cache).

Axis rules:
  - the axis range covers every bar mean and every dot; error bars that leave the range are cut at the range
    and marked with a small grey triangle;
  - profile r2 has no lower bound, so its axis is symmetric about 0 with the largest positive bar setting the
    scale; a bar below the lower limit is cut there and marked with a black triangle (the true values are
    printed);
  - steer pairwise starts at 0.5, the value expected by chance.

Devo, STATE and CellFlow are averaged over three training seeds within each data point (seeds are the data
points for Tasks 3 and 4). The horizontal jitter of the dots is random; the random seed is fixed.

Input   source_data/embryo/model_cache/
Output  panels/FigureS2/figS2_S4_benchmark_all_metrics.pdf and .csv (n, mean, s.e.m. and values of every bar)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import out

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

import score_cache as S
import seed_groups as SG
from benchmark_tasks import TASKS, colname

MODE = "dep"                       # conditioning mode in which the Devo model is read from the cache
DEVO = "Devo (latent)"             # the model of main Figure 2
# names in the score cache, in the order of the bars: learned models, text generators, fitted baselines,
# retrieval baselines, reference levels
BASE = ["STATE-expr (rp)", "STATE-embed (rp)",
        "CellFlow-gene (rp)", "CellFlow-pca (rp)", "CellFlow-vae (rp)",
        "[textgen] C2S zero-shot", "[textgen] InstructCell",
        "Linear sc (all traj)", "Linear bulk (bulk-scored)", "Linear bulk (sc emission)",
        "1-NN (bulk)", "1-NN (cell retrieval)", "Copy", "Resample",
        "Mean (bulk)"]
ORDER = [DEVO] + BASE

LABEL = {DEVO: "Devo",
         "CellFlow-gene (rp)": "CellFlow-gene", "CellFlow-pca (rp)": "CellFlow-pca",
         "CellFlow-vae (rp)": "CellFlow-vae",
         "STATE-expr (rp)": "STATE-expr", "STATE-embed (rp)": "STATE-embed",
         "[textgen] C2S zero-shot": "C2S zero-shot",
         "[textgen] InstructCell": "InstructCell",
         "Linear sc (all traj)": "Linear sc",
         "Linear bulk (bulk-scored)": "Linear bulk", "Linear bulk (sc emission)": "Linear bulk sc",
         "1-NN (bulk)": "1-NN", "1-NN (cell retrieval)": "1-NN cell",
         "Mean (bulk)": "Mean",
         "Resample": "Resample", "Copy": "Copy"}

MCOL = {DEVO: "#2865FF",
        "CellFlow-gene (rp)": "#4c78a8", "CellFlow-pca (rp)": "#6b93bd", "CellFlow-vae (rp)": "#8aaed2",
        "STATE-expr (rp)": "#c44e52", "STATE-embed (rp)": "#d67b7e",
        "[textgen] C2S zero-shot": "#5e8063",
        "[textgen] InstructCell": "#b5e3f5",
        "Linear sc (all traj)": "#CDD4C9", "Linear bulk (bulk-scored)": "#8f9d86",
        "1-NN (bulk)": "#C5CED6", "1-NN (cell retrieval)": "#dbe2e7",
        "Linear bulk (sc emission)": "#b0bda6",
        "Copy": "#9aa5ad", "Resample": "#bcc4ca",
        "Mean (bulk)": "#777070"}


def main():
    np.random.seed(0)                                   # jitter of the dots
    dots_dropped = []    # (column, model, n) dots outside the axis range, not drawn
    eb_cut = []          # (column, model, sem) error bars cut at the axis range
    rec = []             # one row per drawn bar, written next to the PDF

    HSP, HEAD = 0.62, 0.62      # row gap inside a block and room for the heading, in panel heights
    # every seed of a method is its own model in the cache; load all of them and collapse to one bar
    want = [m for m in set(S.index()["model"]) if SG.group_of(m) in set(ORDER)]
    df = SG.collapse(S.load(sorted(want), MODE))
    models = [m for m in ORDER if m in set(df["model"])]
    # score of real target cells, for the panel titles (not a method, so it has no bar)
    ce = S.load(["Data ceiling"], MODE)
    ceil = ce.assign(value=ce["value"].astype(float)).groupby("column")["value"].mean().to_dict()
    colors = [MCOL[m] for m in models]

    # one block per task with a bold heading, metrics four across
    blocks = [(head, [items[k:k + 4] + [None] * (4 - len(items[k:k + 4])) for k in range(0, len(items), 4)])
              for head, items in TASKS]
    nrow = sum(len(rr) for _, rr in blocks)
    h = 0.48 * nrow + 0.28 * len(blocks) + 1.55
    fig = plt.figure(figsize=(7.2, h), dpi=600)
    # a block of n rows holds n panels, n - 1 gaps and the heading, so every panel has the same height
    gs0 = fig.add_gridspec(len(blocks), 1, left=0.0, right=1.0, top=1 - 0.10 / h, bottom=1.25 / h,
                           height_ratios=[len(rr) + HSP * (len(rr) - 1) + HEAD for _, rr in blocks],
                           hspace=0.0)
    x = np.arange(len(models))
    L, R = 0.135, 0.995
    last_ax = {}                              # column -> lowest drawn axis, which carries the method names

    for bi, (head, rr) in enumerate(blocks):
        sf = fig.add_subfigure(gs0[bi])
        axs = sf.subplots(len(rr), 4, squeeze=False)
        sf.subplots_adjust(left=L, right=R, top=1 - HEAD / (len(rr) + HSP * (len(rr) - 1) + HEAD), bottom=0.06,
                           hspace=HSP, wspace=0.34)
        sf.text(0.5, 1 - 0.05 / (len(rr) + HSP * (len(rr) - 1) + HEAD), head, ha="center", va="top",
                fontsize=8.5, fontweight="bold")
        for r in range(len(rr)):
            for c in range(4):
                ax = axs[r][c]
                item = rr[r][c]
                if item is None:
                    ax.set_visible(False)
                    continue
                key, mlab = item
                col = colname(head, mlab)
                sub = df[df["column"] == col]
                # The lower limit is decided before drawing. Nothing is drawn outside the axis range (bars,
                # error bars and dots are cut or dropped), so the PDF carries no clipping path.
                floor = None
                if col.endswith("_profile_r2"):
                    av = sub[sub["model"].isin(models)]["value"].astype(float)
                    p = float(av[av > 0].max()) if (av > 0).any() else 0.0
                    if p > 0:
                        floor = -p * 1.15
                trunc, ebars, mus, dots = [], [], [], []
                for i, m in enumerate(models):
                    g = sub[sub["model"] == m]
                    if g.empty:
                        continue                      # no value: no bar
                    v = g["value"].astype(float).values
                    agg = (g["resolution"] == "agg").all()   # a single published mean without data points
                    mu = float(np.mean(v))
                    rec.append(dict(task=head.split("  ")[0], metric=mlab, column=col, method=LABEL.get(m, m),
                                    n=len(v), mean=mu,
                                    sem=float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan,
                                    data_ceiling=ceil.get(col, np.nan), values=";".join(f"{t:.4f}" for t in v)))
                    mu_d = mu if floor is None else max(mu, floor)
                    if not agg and 1 < len(v) <= 10:
                        dots.append((i, m, np.asarray(v, dtype=float)))
                    if floor is not None and mu < floor:
                        trunc.append((i, m, mu))
                    ax.bar(i, mu_d, color=colors[i], width=0.78, edgecolor="white", linewidth=0.3)
                    if not agg and len(v) > 1:
                        ebars.append((i, m, mu_d, float(np.std(v, ddof=1) / np.sqrt(len(v)))))
                    mus.append(mu_d)
                if mus:
                    # range from the bar means and the drawn dots: 0 always included, 12% padding
                    vals = list(mus) + [t for _, _, vv in dots for t in vv if floor is None or t >= floor]
                    lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
                    pad = 0.12 * max(hi - lo, 0.05)
                    lim = [lo - pad if lo < 0 else 0.0, hi + pad]
                    if col == "Task7_steer_pairwise":
                        lim = [0.5, max(hi, 0.55) + pad]
                    elif floor is not None:
                        lim = [floor, -floor]
                    if lo == 0.0 and min(vals) >= 0 and any(mu_ - se_ < 0 for _, _, mu_, se_ in ebars):
                        lim[0] = -pad * 0.5            # room below 0 for error bars that cross it
                    for i, m, mu_, se_ in ebars:
                        if floor is not None and mu_ <= floor + 1e-9:
                            eb_cut.append((col, m, round(se_, 3)))      # the bar itself is cut: no error bar
                            continue
                        lo_e, hi_e = max(mu_ - se_, lim[0]), min(mu_ + se_, lim[1])
                        ax.errorbar(i, mu_, yerr=[[mu_ - lo_e], [hi_e - mu_]], color="k", capsize=1.2, lw=0.6,
                                    clip_on=False)
                        for end, bound, mk in ((mu_ + se_, lim[1], "^"), (mu_ - se_, lim[0], "v")):
                            if (mk == "^" and end > bound) or (mk == "v" and end < bound):
                                ax.plot([i], [bound], marker=mk, ms=2.2, color="0.35", clip_on=False, zorder=5,
                                        linestyle="none")
                                if (col, m, round(se_, 3)) not in eb_cut:
                                    eb_cut.append((col, m, round(se_, 3)))
                    for i, m, vv in dots:
                        keep = (vv >= lim[0]) & (vv <= lim[1])
                        if (~keep).any():
                            dots_dropped.append((col, m, int((~keep).sum())))
                        ax.scatter(np.full(keep.sum(), i) + np.random.uniform(-.17, .17, keep.sum()), vv[keep],
                                   s=2.4, color="k", zorder=3, linewidths=0, rasterized=True, clip_on=False)
                    ax.set_ylim(*lim)
                ax.axhline(0, color="black", lw=0.4)
                if col == "Task7_steer_pairwise":
                    ax.set_ylim(bottom=0.5)
                elif floor is not None:
                    ax.set_ylim(floor, -floor)
                    for i, m, tv in trunc:           # black triangle at the limit for every cut bar
                        ax.plot([i], [floor], marker="v", ms=2.6, color="k", clip_on=False,
                                zorder=5, linestyle="none")
                    if trunc:
                        print(f"  {col}: lower limit {floor:.2f}; cut bars -> "
                              + ", ".join(f"{m} ({tv:.2f})" for _, m, tv in trunc))
                cv = ceil.get(col)
                ax.set_title(mlab if cv is None else f"{mlab} ({cv:.3f})", fontsize=7.2, pad=2.0)
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3))
                ax.tick_params(axis="y", labelsize=6.5, pad=1, length=2)
                ax.set_xticks(x)
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=2)
                last_ax[c] = ax
                ax.set_xlim(-0.65, len(models) - 0.35)
                for s_ in ("top", "right"):
                    ax.spines[s_].set_visible(False)

    for c, ax in last_ax.items():
        ax.set_xticklabels([LABEL.get(m, m) for m in models], rotation=90, fontsize=5.8)
        ax.tick_params(axis="x", length=2, pad=1)

    pdf = out("FigureS2", "figS2_S4_benchmark_all_metrics.pdf")
    fig.savefig(pdf, transparent=True, bbox_inches="tight", pad_inches=0.02)
    pd.DataFrame(rec).to_csv(out("FigureS2", "figS2_S4_benchmark_all_metrics.csv"), index=False)
    ncols = sum(len(items) for _, items in TASKS)
    if dots_dropped:
        print("  dots outside the axis range, not drawn: " + ", ".join(
            f"{c.split('_')[-1]}/{m} x{n}" for c, m, n in dots_dropped))
    if eb_cut:
        print("  error bars cut at the axis range (true s.e.m.): "
              + ", ".join(f"{c}/{m} {se}" for c, m, se in eb_cut))
    print(f"saved {pdf}  ({len(models)} models x {ncols} metrics, {len(blocks)} task blocks)")


if __name__ == "__main__":
    main()
