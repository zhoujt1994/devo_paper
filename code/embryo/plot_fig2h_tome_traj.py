#!/usr/bin/env python
"""Figure 2H (left): the lineage tree between E5.5 epiblast and the nine E8.5a fates of the steering test.

Content. The ancestor-descendant graph of the published mouse lineage tree (TOME; table tome_edges.csv,
578 edges), restricted to the stages E5.5 to E8.5a and then to the ancestors of the nine fates: start from
the nine fates at E8.5a and walk to the parents. Only the stages from which Figure 2H starts a prediction
are drawn (E5.5, E6.25, E6.5, E7.0, E7.25, E8.0) plus the target stage E8.5a. A kept node is linked to every
node that it reaches at the next kept stage through the dropped stages; the edge weight is the largest
product of weights along such a path.

Layout. One coordinate is the stage; the other is an order within the stage that reduces edge crossings
(barycentre sweeps). Dot colour = cell type; the nine fates have the colours of Figure 2H. Edge width = edge
weight. Ringed dots are the source populations of Figure 2H. Two orientations are written; the assembled
figure uses the vertical one.

Input   source_data/embryo/tome_edges.csv
Outputs panels/Figure2/fig2h_tome_traj.pdf, panels/Figure2/fig2h_tome_traj_vertical.pdf
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EDGES = SRC / "embryo" / "tome_edges.csv"
# The nine fates of the steering test (Figure 2H and 2I).
FULL9 = ["hindbrain", "forebrain/midbrain", "spinal cord", "first heart field",
         "second heart field", "paraxial mesoderm b", "primitive erythroid cells",
         "endothelium", "gut"]
# Stage names as written in the lineage table: E7.0 is `E7` and E8.0 is `E8`.
ALL_STAGES = ["E5.5", "E6.25", "E6.5", "E6.75", "E7", "E7.25", "E7.5", "E7.75", "E8",
              "E8.25", "E8.5a"]
NICE = {"E7": "E7.0", "E8": "E8.0"}          # display names
# Drawn stages: the source stages of Figure 2H (union over the two specified fates) and the target stage.
STAGES = ["E5.5", "E6.25", "E6.5", "E7", "E7.25", "E8", "E8.5a"]
FS = 10.0        # one font size for the whole panel


def load_cone():
    """Lineage edges restricted to the stage range, then to the ancestors of the nine fates."""
    e = pd.read_csv(EDGES)
    have = set(e.anc_stage) | set(e.desc_stage)
    missing = [s for s in ALL_STAGES if s not in have]
    assert not missing, f"stage names not in tome_edges.csv: {missing}"
    e = e[e.anc_stage.isin(ALL_STAGES) & e.desc_stage.isin(ALL_STAGES)].copy()

    low = {x.lower() for x in FULL9}
    seed = {("E8.5a", c) for c in e[e.desc_stage == "E8.5a"].desc_ct.unique() if c.lower() in low}
    assert len(seed) == len(FULL9), f"only {len(seed)}/{len(FULL9)} fates found at E8.5a"

    par = defaultdict(list)
    for r in e.itertuples():
        par[(r.desc_stage, r.desc_ct)].append(((r.anc_stage, r.anc_ct), float(r.weight)))
    seen, frontier = set(), seed
    while frontier:
        seen |= frontier
        frontier = {p for nd in frontier for p, _ in par.get(nd, []) if p not in seen}
    ed = [(( r.anc_stage, r.anc_ct), (r.desc_stage, r.desc_ct), float(r.weight))
          for r in e.itertuples()
          if (r.anc_stage, r.anc_ct) in seen and (r.desc_stage, r.desc_ct) in seen]
    seen, ed = contract(seen, ed)
    return sorted(seen), ed


def contract(nodes, edges):
    """Drop the stages that are not drawn and link the kept nodes through them.

    Each kept node is linked to every node that it reaches at the next kept stage through the dropped
    stages. The edge weight is the largest product of weights along such a path.
    """
    kept = set(STAGES)
    kids = defaultdict(list)
    for a, b, w in edges:
        kids[a].append((b, w))
    keep_nodes = {n for n in nodes if n[0] in kept}
    out, best = [], {}
    for n in keep_nodes:
        stack = [(n, 1.0)]
        while stack:
            cur, w = stack.pop()
            for nb, ew in kids.get(cur, []):
                ww = w * ew
                if nb[0] in kept:
                    k = (n, nb)
                    if ww > best.get(k, 0.0):
                        best[k] = ww
                else:
                    stack.append((nb, ww))
    for (a, b), w in best.items():
        out.append((a, b, w))
    # report a kept node that has no link in either direction (none is expected)
    linked = {a for a, _b, _w in out} | {b for _a, b, _w in out}
    orphan = sorted(keep_nodes - linked)
    if orphan:
        print(f"  NOTE {len(orphan)} node(s) with no contracted edge: {orphan[:5]}")
    return keep_nodes, out


def palette(nodes):
    """Colours of Figure 2H for the nine fates (tab20, indexed by the sorted fate names); the other
    cell types take the remaining colours of the tab20 families."""
    tab20 = plt.get_cmap("tab20")
    fates = sorted(FULL9)
    col = {c: tab20(i % 20) for i, c in enumerate(fates)}
    used = {tuple(np.round(v, 5)) for v in col.values()}
    rest = [c for nm in ("tab20b", "tab20c", "tab20") for c in plt.get_cmap(nm).colors
            if tuple(np.round(c + (1.0,), 5)) not in used]
    others = sorted({ct for _s, ct in nodes if ct.lower() not in {f.lower() for f in fates}})
    for i, ct in enumerate(others):
        col[ct.lower()] = rest[i % len(rest)]
    return {k.lower(): v for k, v in col.items()}


def order_nodes(nodes, edges):
    """Position of each node within its stage: barycentre sweeps, so that connected nodes line up."""
    by_stage = defaultdict(list)
    for s, ct in nodes:
        by_stage[s].append(ct)
    # the last stage starts in the sorted fate order of Figure 2H
    fate_rank = {c.lower(): i for i, c in enumerate(sorted(FULL9))}
    by_stage[STAGES[-1]].sort(key=lambda c: fate_rank.get(c.lower(), 99))
    for s in STAGES[:-1]:
        by_stage[s].sort()
    pos = {(s, ct): i for s in STAGES for i, ct in enumerate(by_stage[s])}

    kids = defaultdict(list); pars = defaultdict(list)
    for a, b, _w in edges:
        kids[a].append(b); pars[b].append(a)
    for _sweep in range(24):                       # alternate backward / forward barycentre passes
        for direction in (-1, +1):
            seq = STAGES[::-1] if direction < 0 else STAGES
            for s in seq:
                nbr = pars if direction > 0 else kids
                cur = by_stage[s]
                key = {}
                for ct in cur:
                    ns = nbr.get((s, ct), [])
                    key[ct] = (np.mean([pos[n] for n in ns]) if ns else pos[(s, ct)])
                cur.sort(key=lambda ct: (key[ct], ct))
                for i, ct in enumerate(cur):
                    pos[(s, ct)] = i
    # centre each column vertically
    height = max(len(v) for v in by_stage.values())
    return {(s, ct): pos[(s, ct)] + (height - len(by_stage[s])) / 2.0
            for s in STAGES for ct in by_stage[s]}, height


# Abbreviations of the cell-type names that are wider than the gap between columns.
SHORT = {"primitive streak and adjacent ectoderm": "Prim. streak",
         "hematoendothelial progenitors": "Hemato-endo.",
         "primitive erythroid cells": "Prim. erythroid",
         "anterior primitive streak": "Ant. streak",
         "definitive endoderm": "Def. endo.",
         "caudal neuroectoderm": "Caudal NE",
         "rostral neuroectoderm": "Rostral NE",
         "blood progenitors": "Blood prog.",
         "mixed mesoderm": "Mixed meso.",
         "nascent mesoderm": "Nascent meso.",
         "splanchnic mesoderm": "Splanch. meso.",
         "paraxial mesoderm b": "Paraxial meso. B",
         "forebrain/midbrain": "Fore/midbrain",
         "first heart field": "1st heart field",
         "second heart field": "2nd heart field"}


def _short(t):
    return SHORT.get(t.lower(), t)


def p6_sources():
    """The (stage, cell type) from which each x position of Figure 2H starts; ringed on the plot.

        hindbrain          E8.0 rostral neuroectoderm / E7.25 epiblast / E6.5 epiblast
                           / E6.25 epiblast / E5.5 epiblast
        first heart field  E8.0 splanchnic mesoderm / E7.25 nascent mesoderm / E7.0 nascent
                           mesoderm / E6.25 epiblast / E5.5 epiblast
    """
    return {("E8", "rostral neuroectoderm"), ("E7.25", "epiblast"), ("E6.5", "epiblast"),
            ("E6.25", "epiblast"), ("E5.5", "epiblast"),
            ("E8", "splanchnic mesoderm"), ("E7.25", "nascent mesoderm"),
            ("E7", "nascent mesoderm")}


def render(orient="h"):
    """orient='h': time from left to right. orient='v': time from top to bottom; only the nine fates
    are labelled in this orientation."""
    nodes, edges = load_cone()
    col = palette(nodes)
    y, height = order_nodes(nodes, edges)
    V = (orient == "v")
    # one coordinate mapper for both builds: stage -> along-time axis, within-stage -> across
    def xy(s, ct):
        t, a = STAGES.index(s), y[(s, ct)]
        return (a, t) if V else (t, a)

    fig, ax = plt.subplots(figsize=(3.0, 5.0) if V else (4.0, 3.0), dpi=600)
    # Margins are set explicitly and the file is saved without bbox_inches="tight", so that the page has
    # exactly the requested size; the labels are drawn outside the axes and need room inside the canvas.
    if V:
        # top leaves room for the title plus the rotated "Epiblast"; bottom for the fate strip
        fig.subplots_adjust(left=0.19, right=0.99, top=0.90, bottom=0.30)
    else:
        fig.subplots_adjust(left=0.13, right=0.74, top=0.90, bottom=0.15)
    for (sa, ca), (sb, cb), w in edges:
        (xa, ya), (xb, yb) = xy(sa, ca), xy(sb, cb)
        ax.plot([xa, xb], [ya, yb], color="0.72", lw=0.35 + 1.5 * w,
                solid_capstyle="round", zorder=1, clip_on=False)
    src6 = p6_sources()
    for s, ct in nodes:
        is_src = (s, ct.lower()) in src6
        px, py = xy(s, ct)
        ax.scatter([px], [py], s=34 if is_src else 22, color=col.get(ct.lower(), "0.6"),
                   edgecolor="0.15" if is_src else "white",
                   linewidths=0.9 if is_src else 0.4, zorder=3, clip_on=False)
    # Each cell type is labelled once. A cell type that is present at the last stage is labelled there.
    # A cell type that ends before the last stage is labelled at the earliest stage at which it appears.
    terminal = {ct.lower() for st, ct in nodes if st == STAGES[-1]}
    first = {}
    for s, ct in nodes:
        k = ct.lower()
        if k in terminal:
            continue
        if k not in first or STAGES.index(s) < STAGES.index(first[k][0]):
            first[k] = (s, ct)
    lab_at = {(s, ct) for s, ct in first.values()}
    for s, ct in nodes:
        last = (s == STAGES[-1])
        # the vertical orientation labels only the cell types of the last stage
        if V and not last:
            continue
        if not last and (s, ct) not in lab_at:
            continue
        px, py = xy(s, ct)
        if V:
            # names are set vertically, below the dots of the last stage
            if last:
                dy, va = 0.22, "top"
            else:
                dy, va = (-0.22 if int(round(px)) % 2 == 0 else -0.62), "bottom"
            ax.text(px, py + dy, _short(ct), fontsize=FS, rotation=90,
                    ha="center", va=va, color="0.15", zorder=4, clip_on=False)
        else:
            ax.text(px + (0.13 if last else 0.0), py + (0 if last else 0.34), _short(ct),
                    fontsize=FS, ha="left" if last else "center",
                    va="center" if last else "bottom", color="0.15", zorder=4, clip_on=False)
    for s in STAGES:
        if V:
            ax.text(-0.9, STAGES.index(s), NICE.get(s, s), fontsize=FS, ha="right",
                    va="center", fontweight="bold", clip_on=False)
        else:
            ax.text(STAGES.index(s), -1.15, NICE.get(s, s), fontsize=FS, ha="center",
                    va="top", fontweight="bold", clip_on=False)
    if V:
        ax.set_xlim(-1.0, height + 0.2)
        ax.set_ylim(-0.5, len(STAGES) - 0.5)
        ax.invert_yaxis()
    else:
        ax.set_xlim(-0.6, len(STAGES) - 0.4)
        ax.set_ylim(-1.4, height + 0.2)
        ax.invert_yaxis()
    ax.axis("off")
    ax.set_title("TOME lineage to the 9 fates" if V else
                 "TOME lineage to the 9 forced fates; ringed = panel-6 sources",
                 fontsize=FS, pad=4)
    sfx = "_vertical" if V else ""
    pdf = out("Figure2", f"fig2h_tome_traj{sfx}.pdf")
    fig.savefig(pdf, transparent=True)
    plt.close(fig)
    print(f"saved {pdf}  ({len(nodes)} nodes, {len(edges)} edges)")


def main():
    render("h")
    render("v")
    nodes, _ = load_cone()
    for s in STAGES:
        n = sum(1 for a, _c in nodes if a == s)
        print(f"    {NICE.get(s, s):7s} {n:2d} cell types")


if __name__ == "__main__":
    main()
