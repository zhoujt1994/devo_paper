#!/usr/bin/env python
"""Figure 2G and Figure S5: cell-type transitions under rollout at held-out mouse stages.

Rows are held-out stage pairs; columns are the optimal-transport (OT) reference and four methods under
rollout. Every column has the same left blocks: the 12 most abundant source cell types of the OT reference,
at their OT proportions renormalised among the 12. The width of a ribbon is that proportion times the
method's P(target type | source type), computed over all target types. Cells assigned to a target type
outside the 12 drawn ones flow into a white block. A source type for which the method generated no cell is
hatched and sends no ribbon. The transition maps of Devo, STATE and CellFlow are means over three seeds.
The two numbers above a panel are read from the scored tables: the row-wise Pearson correlation of the
transition map with the OT reference, and the same after removal of the transitions that keep the cell type.

    python code/embryo/plot_ct_sankey.py           # Figure 2G size (the figure uses the row E12.5 -> E13.5)
    python code/embryo/plot_ct_sankey.py compact   # Figure S5 size

Inputs (source_data/embryo/)
  ct_matrices_rollout_mouse_fig2g.npz            keys "<pair>|<model>": cell-type transition matrix;
                                                 "<pair>|labels_src", "<pair>|labels_tgt": cell-type names
  ct_alignment_rollout_mouse_fig2g.csv           row_r per (model, pair)
  ct_alignment_offdiag_rollout_mouse_fig2g.csv   od_row_r per (model, pair)
Outputs panels/Figure2/fig2g_sankey_rollout.pdf, panels/FigureS5/figS5_sankey_rollout_compact.pdf
"""
import re
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Patch

IN = SRC / "embryo"
Z = np.load(IN / "ct_matrices_rollout_mouse_fig2g.npz")

# column title -> keys of the runs that are averaged
COLUMNS = [("OT ground truth", ["OT"]),
           ("Devo", ["hoct_symdrop_latae200r5_s42", "hoct_symdrop_latae200r5_s1", "hoct_symdrop_latae200r5_s2"]),
           ("STATE", ["state_expr_nc_tgt_bal", "state_expr_nc_tgt_bal_s1", "state_expr_nc_tgt_bal_s2"]),
           ("CellFlow", ["cf_gene_alnu_s0_it180000", "cf_gene_alnu_s1_it180000", "cf_gene_alnu_s2_it180000"]),
           ("Copy", ["copy_rollout"])]
DROP_PAIRS = {"E4.5_E5.25"}    # this pair has an OT matrix and no method output
TOPK = 12                      # cell types drawn per side
GAP = 0.012                    # vertical gap between blocks
VIS_MIN = 0.002                # a cell type enters the key if one of its blocks is taller than this
RIB_A = 0.55                   # ribbon colour = cell-type colour blended with white at this weight
CRAWL_THRESH = 0.20
OTHER_COL = "white"


def stage_key(p):
    m = re.findall(r"[\d.]+", p)
    return float(m[0]) if m else 0.0


def ct_colors():
    """One colour per cell type, shared by all panels. Cell types are ranked by their total OT mass over
    all stage pairs, so that the most abundant ones receive the most distinct colours."""
    flow = {}
    for k in Z.files:
        if not k.endswith("|OT"):
            continue
        p = k[:-3]; M = Z[k].astype(float); sl = Z[f"{p}|labels_src"]; tl = Z[f"{p}|labels_tgt"]
        for i, n in enumerate(sl): flow[n] = flow.get(n, 0.0) + float(M[i].sum())
        for j, n in enumerate(tl): flow[n] = flow.get(n, 0.0) + float(M[:, j].sum())
    pal = [c for nm in ("tab20", "tab20b", "tab20c") for c in plt.get_cmap(nm).colors]
    names = [n for n, _ in sorted(flow.items(), key=lambda x: -x[1])]
    return {n: pal[i % len(pal)] for i, n in enumerate(names)}


CT_COLOR = ct_colors()


def blend(c, a=RIB_A, bg=(1.0, 1.0, 1.0)):
    """Opaque colour that equals `c` at opacity `a` on white (an opaque fill stays editable in the PDF)."""
    r, g, b = mcolors.to_rgb(c)
    return (a * r + (1 - a) * bg[0], a * g + (1 - a) * bg[1], a * b + (1 - a) * bg[2])


def ribbon(ax, y0a, y0b, y1a, y1b, color):
    verts = [(0.12, y0a), (0.5, y0a), (0.5, y1a), (0.88, y1a), (0.88, y1b), (0.5, y1b), (0.5, y0b), (0.12, y0b),
             (0.12, y0a)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.LINETO, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=blend(color), edgecolor="none", lw=0, clip_on=False))


def compute_order(Mref):
    """Order of the TOPK source and target types, from the OT matrix. Targets: start from the largest source
    type, append its targets with P(target | source) >= CRAWL_THRESH, then move to the source type that shares
    most mass with the targets just added. Sources: grouped by their main target."""
    si = np.argsort(Mref.sum(1))[::-1][:TOPK]; ti = np.argsort(Mref.sum(0))[::-1][:TOPK]
    A = Mref[np.ix_(si, ti)].astype(float); nS, nT = A.shape
    P = A / np.maximum(A.sum(1, keepdims=True), 1e-9)
    co = []; PR = set(); PC = set(); cur = int(np.argmax(A.sum(1)))
    while len(PR) < nS:
        PR.add(cur); added = []
        for c in np.argsort(-P[cur]):
            if P[cur, c] < CRAWL_THRESH: break
            if c in PC: continue
            PC.add(c); co.append(c); added.append(c)
        if not added:
            for c in np.argsort(-P[cur]):
                if c not in PC: PC.add(c); co.append(c); added.append(c); break
        rem = [r for r in range(nS) if r not in PR]
        if not rem: break
        cur = (max(rem, key=lambda r: (A[r][added].sum(), A[r].sum())) if added
               else max(rem, key=lambda r: A[r].sum()))
    co += [c for c in range(nT) if c not in PC]
    colpos = np.empty(nT, int)
    for i, c in enumerate(co): colpos[c] = i
    amax = P.argmax(1)
    ro = sorted(range(nS), key=lambda r: (colpos[amax[r]], -P[r, amax[r]]))
    return si[ro], ti[co]


def draw(ax, M, sl, tl, si, ti, src_w, title):
    """One panel. Returns (cell types with a visible block, drew the 'other target types' block,
    has a source type without generated cells)."""
    M = np.asarray(M, dtype=float)
    Mrow = M[si, :]; w = np.asarray(src_w, dtype=float)
    rowtot = Mrow.sum(1); empty = rowtot <= 0
    sl = [sl[i] for i in si]; tl = [tl[j] for j in ti]
    # P(target | source) over ALL target types, restricted afterwards to the drawn ones
    P = np.divide(Mrow[:, ti], rowtot[:, None], out=np.zeros((len(Mrow), len(ti))), where=rowtot[:, None] > 0)
    srch = w / max(w.sum(), 1e-12)                 # left block heights: OT proportions among the drawn types
    flow = P * srch[:, None]
    flow_oth = np.where(empty, 0.0, 1.0 - P.sum(1)) * srch; flow_oth[flow_oth < 1e-12] = 0.0
    tgth = flow.sum(0); oth_h = float(flow_oth.sum())
    vis = set(); has_other = False; has_empty = False
    sy = 1.0; scol = {}; syc = {}
    for i, h in enumerate(srch):
        if h > VIS_MIN: vis.add(str(sl[i]))
        col = CT_COLOR.get(sl[i], "0.6")
        if h > 1e-9:
            ax.add_patch(plt.Rectangle((0.06, sy - h), 0.06, h, color=col, clip_on=False))
        scol[i] = col; syc[i] = sy
        if empty[i] and h > 0:                     # no generated cell of this source type
            ax.add_patch(plt.Rectangle((0.06, sy - h), 0.06, h, facecolor="white", alpha=0.55, edgecolor="0.3",
                                       hatch="//////", lw=0.25, clip_on=False))
            has_empty = True
        sy -= h + GAP
    ty = 1.0; tyc = {}
    for j, h in enumerate(tgth):
        if h > VIS_MIN: vis.add(str(tl[j]))
        if h > 1e-9:
            ax.add_patch(plt.Rectangle((0.88, ty - h), 0.06, h, color=CT_COLOR.get(tl[j], "0.6"), clip_on=False))
        tyc[j] = ty; ty -= h + GAP
    oth_y = ty
    if oth_h > 1e-6:                               # cells assigned outside the drawn target types
        ax.add_patch(plt.Rectangle((0.88, ty - oth_h), 0.06, oth_h, facecolor=OTHER_COL, edgecolor="0.25", lw=0.4,
                                   clip_on=False))
        has_other = True
    for i in range(len(sl)):
        for j in range(len(tl)):
            f = flow[i, j]
            if f <= 0: continue
            cy = syc[i]; ty0 = tyc[j]              # each ribbon starts where the previous one ended
            ribbon(ax, cy, cy - f, ty0, ty0 - f, scol[i]); syc[i] -= f; tyc[j] -= f
        f = flow_oth[i]
        if f > 0:
            cy = syc[i]; ribbon(ax, cy, cy - f, oth_y, oth_y - f, scol[i]); syc[i] -= f; oth_y -= f
    bot = 1.0 - (1.0 + max(len(sl), len(tl)) * GAP)
    ax.set_xlim(-0.35, 1.35); ax.set_ylim(bot - 0.02, 1.03); ax.axis("off"); ax.set_title(title, fontsize=7.5)
    return vis, has_other, has_empty


def metric_lookup():
    """(model, pair) -> [row_r, od_row_r], from the scored tables."""
    lut = {}
    for f, col, k in ((IN / "ct_alignment_rollout_mouse_fig2g.csv", "row_r", 0),
                      (IN / "ct_alignment_offdiag_rollout_mouse_fig2g.csv", "od_row_r", 1)):
        t = pd.read_csv(f)
        for _, r in t.iterrows():
            v = lut.setdefault((str(r["model"]), str(r["pair"])), [float("nan"), float("nan")])
            v[k] = float(r[col]) if pd.notna(r[col]) else float("nan")
    return lut


def render(panel_w, panel_h, pdf):
    pairs = sorted({k.split("|")[0] for k in Z.files}, key=stage_key)
    pairs = [p for p in pairs if p not in DROP_PAIRS]
    lut = metric_lookup()
    nr, nc = len(pairs), len(COLUMNS)
    fig, axes = plt.subplots(nr, nc, figsize=(panel_w * nc, panel_h * nr), dpi=300,
                             gridspec_kw=dict(wspace=0.06, hspace=0.20))
    axes = np.atleast_2d(axes)
    for ri, p in enumerate(pairs):
        sl = list(Z[f"{p}|labels_src"]); tl = list(Z[f"{p}|labels_tgt"]); Mot = Z[f"{p}|OT"].astype(float)
        si, ti = compute_order(Mot)
        src_w = Mot[si].sum(1)                     # OT mass of each drawn source type
        drawn = set(); any_other = False; any_empty = False
        for ci, (clab, keys) in enumerate(COLUMNS):
            ax = axes[ri, ci]
            mats = [Z[f"{p}|{k}"].astype(float) for k in keys if f"{p}|{k}" in Z.files]
            if not mats:
                ax.axis("off"); continue
            M = np.mean(mats, axis=0)              # mean transition matrix over seeds
            sc = np.array([lut[(k, p)] for k in keys if (k, p) in lut], dtype=float)
            # the OT column is the reference and carries no numbers
            mt = "" if len(sc) == 0 else f"{np.nanmean(sc[:, 0]):.2f}   {np.nanmean(sc[:, 1]):.2f}"
            vis, oth, emp = draw(ax, M, sl, tl, si, ti, src_w, f"{clab}\n{mt}" if ri == 0 else mt)
            drawn |= vis; any_other |= oth; any_empty |= emp
        # one key per row: the cell types drawn in this row, sources first, then targets
        seen, h = set(), []
        for ct in [str(x) for x in sl] + [str(x) for x in tl]:
            if ct in seen or ct not in drawn: continue
            seen.add(ct)
            h.append(Patch(facecolor=CT_COLOR.get(ct, "0.6"), edgecolor="none", label=ct[:28]))
        if any_other:
            h.append(Patch(facecolor=OTHER_COL, edgecolor="0.25", lw=0.4, label="other target types (right)"))
        if any_empty:
            h.append(Patch(facecolor="white", edgecolor="0.3", hatch="//////", lw=0.3,
                           label="no generated cells of this type"))
        if h:
            axes[ri, nc - 1].legend(handles=h, loc="center left", bbox_to_anchor=(1.04, 0.5), fontsize=4.2,
                                    frameon=False, handlelength=0.9, handleheight=0.9, labelspacing=0.28,
                                    borderaxespad=0.0, ncol=1 if len(h) <= 26 else 2)
    for ri, p in enumerate(pairs):
        axes[ri, 0].text(-0.42, 0.5, p.replace("_", " -> "), transform=axes[ri, 0].transAxes, rotation=90,
                         va="center", ha="center", fontsize=9, fontweight="bold", clip_on=False)
    fig.suptitle("Source-CT -> target-CT transition (mouse). Rows = timepoint pair, columns = method. "
                 "Transitions only: left = the 12 most abundant real source types (OT proportions among them) "
                 "in every column, ribbons = each method's P(target | source).", fontsize=9, y=1.0)
    fig.savefig(pdf, transparent=True, bbox_inches="tight")
    plt.close(fig); print("saved", pdf)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compact":
        render(1.5, 1.75, out("FigureS5", "figS5_sankey_rollout_compact.pdf"))
    else:
        render(2.9, 2.8, out("Figure2", "fig2g_sankey_rollout.pdf"))
