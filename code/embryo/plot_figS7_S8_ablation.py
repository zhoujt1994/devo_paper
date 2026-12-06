#!/usr/bin/env python
"""Figures S7 and S8: component ablation of the embryo model on all seven tasks.

One file with one block per task and a design matrix below the bars. Figure S7 is the blocks of Tasks 1 and
2; Figure S8 is the blocks of Tasks 3 to 7. Each of the 18 bars is one Devo model trained with three seeds.
The first bar is the reference model (dashed line at its height); the blue bar is the model reported in the
main figures. The matrix gives the components of each model: filled = present (text embedding), half =
one-hot or variant, open = absent.

A bar is the mean over the data points of the metric and the error bar is the s.e.m.; a bar with 2 to 10 data
points also shows every data point as a dot. Seeds are averaged within each data point, except in Tasks 3 and
4, where the three seeds are the data points. A panel whose lowest bar is below -1 is cut at -1 and the cut
bars are marked with a triangle.

The models and their names in each score table are listed in ablation_arms.json. The symmetric-dropout models
are scored in the conditioning mode in which they are used (u only for mouse, stage text only for zebrafish).

Input   source_data/embryo/ablation_scores/
          ablation_arms.json                       bars: label, components, model names per score table
          ev_{mouse,zebra}_<stage>.csv             Tasks 1, 2 one-step, one row per (model, cell type)
          ev_{mouse,zebra}roll_<stage>.csv         Tasks 1, 2 rollout
          laststep_onestep_anova.csv               Tasks 3, 4
          ct_alignment[_offdiag][_rollout]_<species>.csv   Tasks 5, 6
          fidelity_metrics_noclip.csv, pairwise_metrics_noclip.csv   Task 7
Output  panels/FigureS7/figS7_S8_ablation.pdf and .csv (n, mean, s.e.m. and values of every bar)
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from benchmark_tasks import TASKS

SC = SRC / "embryo" / "ablation_scores"
_DROPPED = []   # (panel, n) dots below the lower limit, not drawn

# the five fates of the Task 7 marker correlation
HARD = {"hindbrain", "forebrain/midbrain", "spinal cord", "first heart field", "second heart field"}
# metrics with one value per held-out stage (constant over the cell types of a stage in the score table)
POP = ["delta_pearson_pop", "fc_pearson_pop", "delta_pearson_pop_gensrc", "fc_pearson_pop_gensrc",
       "proportion_corr", "ct_coverage_ratio"]

# design matrix: (row key, level of the reference model, {level: glyph})
ROWS = [
    ("latent space",    "off",      {"off": "open", "on": "full"}),
    ("stage/U dropout", "off",      {"on": "full", "off": "open"}),
    ("known-gf src drop", "off",    {"on": "full", "off": "open"}),
    ("stage encoding",  "LLM",      {"LLM": "full", "1h": "half", "off": "open"}),
    ("species encoding", "LLM",     {"LLM": "full", "1h": "half"}),
    ("gf encoding",     "LLM",      {"LLM": "full", "1h": "half"}),
    ("U scalar",        "on",       {"on": "full", "off": "open"}),
    ("Delta-U scalar",  "on",       {"on": "full", "off": "open"}),
    ("moment loss",     "on",       {"on": "full", "off": "open"}),
    ("source token",    "isolated", {"isolated": "full", "legacy": "half"}),
    ("SS re-predict",   "off",      {"off": "open", "rep": "full"}),
    ("ZINB emission",   "off",      {"off": "open", "on": "full"}),
    ("FM / Diffusion",  "FM",       {"FM": "open", "ddpm": "full"}),      # filled = diffusion
    ("OT coupling",     "OT",       {"OT": "full", "shuf": "open"}),
]
# names of the matrix rows as drawn
DISPLAY = {"stage/U dropout": "stage and u dropout", "known-gf src drop": "source dropout (labeled)",
           "gf encoding": "cell-type label encoding", "U scalar": "u scalar", "Delta-U scalar": "Δu scalar",
           "SS re-predict": "scheduled sampling", "ZINB emission": "ZINB output",
           "FM / Diffusion": "diffusion objective"}
# matrix row -> key of the component in ablation_arms.json
KEY = {"stage/U dropout": "drop", "known-gf src drop": "srcdrop", "stage encoding": "stage",
       "species encoding": "species", "gf encoding": "gf", "U scalar": "u", "Delta-U scalar": "du",
       "moment loss": "moment", "source token": "srccond", "SS re-predict": "ss", "ZINB emission": "zinb",
       "OT coupling": "ot", "FM / Diffusion": "proc", "latent space": "latent"}

# A cell type is a data point of a per-cell-type metric only if the model generated at least 30 cells of it.
MIN_NGEN = 30


def bars():
    """[(label, {score source: [model name per seed]}, {component: level})] in the order of ablation_arms.json."""
    return [(a["label"], a["tags"], a["overrides"]) for a in json.load(open(SC / "ablation_arms.json"))]


_C = {}
def _csv(pat):
    if pat not in _C:
        fs = sorted(glob.glob(str(pat)))
        _C[pat] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None
    return _C[pat]


def parts(tags, key):
    """The values that a bar averages for one metric (seeds already averaged). Empty list = nothing scored."""
    src, col = key.split("|")
    # rollout uses the one-step model names (the score tables append `_rollout`); `t6all` is the same Task 7
    # predictions as `t6`, scored on all 9 fates instead of the 5 of HARD
    if src in ("sub", "roll", "zsub", "zroll"):
        tags = tags["zsub" if src.startswith("z") else "sub"]
    else:
        tags = tags["t6" if src == "t6all" else src]
    if src in ("sub", "roll", "zsub", "zroll"):
        sp = "zebra" if src.startswith("z") else "mouse"
        pre = f"ev_{sp}roll" if src.endswith("roll") else f"ev_{sp}"
        d = _csv(SC / f"{pre}_*.csv")
        if d is None or col not in d.columns:
            return []
        suf = "_rollout" if src.endswith("roll") else ""
        if sp == "zebra":                     # zebrafish rows carry the infix `_zebra` in the model name
            have = set(d.model)
            t = [(x + "_zebra") if (x + "_zebra" + suf) in have else x for x in tags]
        else:
            t = list(tags)
        if src.endswith("roll"):
            t = [x + "_rollout" for x in t]
        s = d[d.model.isin(t)]
        if col in POP:
            # one value per (model, stage): without this each stage would be weighted by its number of cell types
            s = s.drop_duplicates(subset=["model", "target"])
            k = ["target"]
        else:
            if "n_gen" in s.columns:
                s = s[s.n_gen >= MIN_NGEN]
            k = ["target", "cell_type"]
        return [float(v) for v in s.groupby(k)[col].mean().values if pd.notna(v)]
    if src == "td":
        d = _csv(SC / "laststep_onestep_anova.csv")
        if d is None:
            return []
        d = d.set_index("model")
        return [float(d.loc[x, col]) for x in tags
                if x in d.index and col in d.columns and pd.notna(d.loc[x, col])]
    if src in ("ctm", "ctmz", "ctmroll", "ctmzroll"):
        sp = "zebrafish" if src in ("ctmz", "ctmzroll") else "mouse"
        rl = "_rollout" if src.endswith("roll") else ""
        f = SC / (f"ct_alignment_offdiag{rl}_{sp}.csv" if col.startswith("od_") else f"ct_alignment{rl}_{sp}.csv")
        d = _csv(f)
        if d is None or col not in d.columns:
            return []
        if "species" in d.columns:
            d = d[d.species == sp]
        s = d[d.model.isin(tags)]
        return [float(v) for v in s.groupby("pair")[col].mean().values if pd.notna(v)]
    d = _csv(SC / ("pairwise_metrics_noclip.csv" if col.startswith("two_way") else "fidelity_metrics_noclip.csv"))
    if d is None or col not in d.columns:
        return []
    s = d[d.model.isin(tags)]
    if not col.startswith("two_way"):
        s = s[s.src == "epi5.5"]              # source cells: E5.5 epiblast
        if src != "t6all":
            s = s[s.forced.isin(HARD)]
        g = s.groupby("forced")[col].mean()
    else:
        k = [c for c in ("anchor", "target", "dist_tag") if c in s.columns]
        g = s.groupby(k)[col].mean()
    return [float(v) for v in g.values if pd.notna(v)]


BLUE, GREY = "#2865FF", "#8a8f98"
HIGHLIGHT = "dropout + latent"        # the model reported in the main figures


def draw(pdf):
    HSP, HEAD = 0.62, 0.62      # row gap inside a block and room for the heading, in panel heights
    SET = bars()
    # bar order of the figure: the reported model directly after the reference model, and
    # "dropout + src drop" before "known-gf src drop"
    i = [s[0] for s in SET].index(HIGHLIGHT)
    SET.insert(1, SET.pop(i))
    ln = [s[0] for s in SET]
    a_, b_ = ln.index("known-gf src drop"), ln.index("dropout + src drop")
    SET[a_], SET[b_] = SET[b_], SET[a_]
    labels = [s[0] for s in SET]
    colors = [BLUE if s[0] == HIGHLIGHT else GREY for s in SET]

    blocks = [(h, [m[k:k + 4] + [None] * (4 - len(m[k:k + 4])) for k in range(0, len(m), 4)]) for h, m in TASKS]
    nrow = sum(len(rr) for _, rr in blocks)
    h = 0.48 * nrow + 0.28 * len(blocks) + 0.85 + 0.15 * len(ROWS)
    fig = plt.figure(figsize=(7.2, h), dpi=600)
    mat_h = 0.16 * len(ROWS) + 0.10
    # a block of n rows holds n panels, n - 1 gaps and the heading, so every panel has the same height
    gs0 = fig.add_gridspec(len(blocks) + 1, 1, left=0.0, right=1.0, top=1 - 0.10 / h, bottom=0.62 / h,
                           height_ratios=[len(rr) + HSP * (len(rr) - 1) + HEAD for _, rr in blocks] + [mat_h],
                           hspace=0.0)
    x = np.arange(len(SET))
    rec = []                    # one row per drawn bar, written next to the PDF
    legend_done = False
    L, R = 0.135, 0.995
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
                    ax.axis("off")
                    if not legend_done:               # the key goes into the first empty panel
                        legend_done = True
                        ax.set_xlim(0, 1)
                        ax.set_ylim(0, 1)
                        ent = [("full", "present / text embedding"), ("half", "one-hot or variant"),
                               ("open", "absent")]
                        for k, (kind, txt) in enumerate(ent):
                            yy = 0.80 - 0.15 * k
                            if kind == "full":
                                ax.plot(0.06, yy, "o", ms=4.2, color="0.15", clip_on=False)
                            elif kind == "open":
                                ax.plot(0.06, yy, "o", ms=4.2, mfc="white", mec="0.35", mew=0.8, clip_on=False)
                            else:
                                ax.plot(0.06, yy, "o", ms=4.2, mfc="white", mec="0.15", mew=0.8, clip_on=False)
                                ax.plot(0.06, yy, "o", ms=4.2, color="0.15", fillstyle="left", markeredgewidth=0)
                            ax.text(0.14, yy, txt, fontsize=6.8, va="center", ha="left")
                        ax.plot([0.02, 0.10], [0.35, 0.35], ls="--", color="0.35", lw=0.9, clip_on=False)
                        ax.text(0.14, 0.35, "reference model", fontsize=6.8, va="center", ha="left")
                        if HIGHLIGHT in labels:
                            ax.bar([0.06], [0.10], width=0.09, bottom=0.14, color=BLUE, edgecolor="white",
                                   linewidth=0.4)
                            ax.text(0.14, 0.19, "reported model", fontsize=6.8, va="center", ha="left")
                    continue
                key, lab = item
                vv = [[v for v in parts(t, key) if v == v] for _, t, _ in SET]
                mean = [np.mean(v) if v else np.nan for v in vv]
                # NaN for a single value, so that no error-bar cap is drawn
                sem = [np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan for v in vv]
                rec += [dict(task=head.split("  ")[0], metric=lab, key=key, model=labels[j], n=len(vv[j]),
                             mean=mean[j], sem=sem[j], values=";".join(f"{t:.4f}" for t in vv[j]))
                        for j in range(len(SET))]
                # The lower limit is decided before drawing; nothing is drawn outside the axis range.
                fin = [v for v in mean if v == v]
                floor = -1.0 if (fin and min(fin) < -1.0) else None
                if floor is None:
                    md, yerr = mean, sem
                else:
                    md = [max(v, floor) if v == v else v for v in mean]
                    lo = [min(s, d - floor) if (s == s and d == d) else s for s, d in zip(sem, md)]
                    yerr = [lo, sem]
                ax.bar(x, md, yerr=yerr, color=colors, edgecolor="white", linewidth=0.4,
                       width=0.8, capsize=1.0, error_kw=dict(lw=0.5), clip_on=False)
                for j, v in enumerate(vv):
                    if 1 < len(v) <= 10:
                        off = np.linspace(-0.18, 0.18, len(v))
                        vd, od = (v, off) if floor is None else (
                            np.asarray(v)[np.asarray(v) >= floor], off[np.asarray(v) >= floor])
                        if len(vd) < len(v):
                            _DROPPED.append((lab, len(v) - len(vd)))
                        ax.scatter(x[j] + od, vd, s=2.6, color="0.12", zorder=5, linewidths=0,
                                   rasterized=True, clip_on=False)
                if mean[0] == mean[0]:                # the reference model is the first bar
                    ax.axhline(mean[0], color="0.35", lw=0.6, ls="--", zorder=1)
                ax.axhline(0, color="black", lw=0.4)
                if floor is not None:
                    vis = [mean[j] + (sem[j] if sem[j] == sem[j] else 0.0)
                           for j in range(len(mean)) if mean[j] == mean[j] and mean[j] > floor]
                    ax.set_ylim(floor, (max(vis) if vis else 1.0) * 1.12)
                    for j, v in enumerate(mean):
                        if v == v and v < floor:
                            ax.plot([x[j]], [floor], marker="v", ms=2.6, color="0.15", clip_on=False, zorder=6)
                            print(f"  {head.split('  ')[0]} {lab}: bar cut at {floor}: {labels[j]} ({v:.1f})")
                ax.set_title(lab, fontsize=7.2, pad=2.0)
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3))
                ax.tick_params(axis="y", labelsize=6.5, pad=1, length=2)
                ax.set_xticks(x)
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=2)
                ax.set_xlim(-0.65, len(SET) - 0.35)
                for s_ in ("top", "right"):
                    ax.spines[s_].set_visible(False)
    # design matrix: one copy per column of panels, with the x geometry of the panels above it
    msf = fig.add_subfigure(gs0[len(blocks)])
    maxs = msf.subplots(1, 4, squeeze=False)
    msf.subplots_adjust(left=L, right=R, top=0.97, bottom=0.06, wspace=0.34)
    for ci_ in range(4):
        ax = maxs[0][ci_]
        ax.set_xlim(-0.65, len(SET) - 0.35)
        ax.set_ylim(-0.5, len(ROWS) - 0.5)
        ax.invert_yaxis()
        for sp_ in ("top", "right", "bottom", "left"):
            ax.spines[sp_].set_visible(False)
        for ri, (rlab, dflt, gmap) in enumerate(ROWS):
            ax.axhline(ri, color="0.92", lw=2.4, zorder=0)
            for ci, (_, _, ov) in enumerate(SET):
                g = gmap.get(ov.get(KEY[rlab], dflt), "full")
                if g == "full":
                    ax.plot(ci, ri, "o", ms=3.6, color="0.15", zorder=3)
                elif g == "open":
                    ax.plot(ci, ri, "o", ms=3.6, mfc="white", mec="0.35", mew=0.7, zorder=3)
                else:
                    ax.plot(ci, ri, "o", ms=3.6, mfc="white", mec="0.15", mew=0.7, zorder=3)
                    ax.plot(ci, ri, "o", ms=3.6, color="0.15", zorder=4, fillstyle="left", markeredgewidth=0)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=2)
        if ci_ == 0:
            ax.set_yticks(range(len(ROWS)))
            ax.set_yticklabels([DISPLAY.get(r[0], r[0]) for r in ROWS], fontsize=6.8)
        else:
            ax.set_yticks([])
    fig.savefig(pdf, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    pd.DataFrame(rec).to_csv(str(pdf)[:-4] + ".csv", index=False)
    print(f"saved {pdf}")
    return SET


# Completeness check. Expected number of data points per bar for one metric of each score source:
#   sub 6 held-out mouse stages, zsub 5 held-out zebrafish stages, td 3 seeds,
#   ctm 5 mouse stage pairs and ctmz 4 zebrafish stage pairs with an off-diagonal score,
#   t6 5 fates (marker correlation), t6all 9 fates.
PROBE = {"sub": "sub|delta_pearson_pop", "zsub": "zsub|delta_pearson_pop", "td": "td|all_step_r",
         "ctm": "ctm|od_row_r", "ctmz": "ctmz|od_row_r", "t6": "t6|marker_corr",
         "t6all": "t6all|landed_acc_zself"}
EXPECT = {"sub": 6, "zsub": 5, "td": 3, "ctm": 5, "ctmz": 4, "t6": 5, "t6all": 9}
# the per-cell-type metrics have a number of data points that depends on the model (printed, not checked)
PERCT = {"sub": "sub|delta_pearson", "zsub": "zsub|delta_pearson"}


def coverage(SET):
    print("\nnumber of data points per bar:")
    gaps = []
    for lab, tags, _ in SET:
        cov = {k: len(parts(tags, col)) for k, col in PROBE.items()}
        pc = {k: len(parts(tags, col)) for k, col in PERCT.items()}
        print(f"  {lab:20s}", cov, " per-cell-type:", pc)
        gaps += [f"{lab:20s} {k:5s} {cov[k]}/{EXPECT[k]}" for k in EXPECT if cov[k] < EXPECT[k]]
    if gaps:
        raise SystemExit("ERROR these bars have fewer data points than expected:\n  " + "\n  ".join(gaps))


if __name__ == "__main__":
    coverage(draw(out("FigureS7", "figS7_S8_ablation.pdf")))
    if _DROPPED:
        from collections import Counter
        cnt = Counter()
        for p_, n_ in _DROPPED:
            cnt[p_] += n_
        print("  dots below the lower limit, not drawn: " + ", ".join(f"{k} x{v}" for k, v in sorted(cnt.items())))
