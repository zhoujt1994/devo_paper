#!/usr/bin/env python
"""Figure S10A: design of the morphogen screen in the two induction backgrounds, with perturbation strength.

Two matrices, iGlut (NGN2 induction, top) and iGABA (ASCL1 induction, bottom). Rows are doses of BMP4 or SHH,
columns are dose combinations of the other factors (CHIR, XAV, FGF8, RA). The colour of a matrix cell says whether
its cocktail is in training or held out in that background. A hatched cell has no paired data in that background:
the cocktail was not applied there, or its plate has no control cells. The red box marks the SHH x FGF8 cocktails,
which are always held out.

The inner square shows the perturbation strength of the cocktail; its area grows linearly with the strength.

    strength = sqrt( max(0, ||m_c - m_0||^2 - s_c^2 / n_c - s_0^2 / n_0) )

m_c and m_0 are the mean log1p expression of the cocktail and of the control cells of the same plate over a
2,000-gene panel, n is the number of cells and s^2 is the within-group variance summed over genes, so the two
subtracted terms are the expected sampling noise. Plates are averaged with the cell number as weight.

A cocktail takes part in the split only if it has a same-plate control in at least one background (154 of the
206 cocktails of the screen).

Input   source_data/morphogen/design/panel_a_strength.csv   one row per (cocktail, background): n_cells, strength
Output  panels/FigureS10/figS10a_design.pdf
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np
import pandas as pd

import design_style as S
S.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch, Polygon

import design_grid as A

STRENGTH = SRC / "morphogen" / "design" / "panel_a_strength.csv"
BG = [("NGN2", "iGlut"), ("ASCL1", "iGABA")]

# Colours of the morphogens in the row and column bands.
MORPH = {"BMP4": "#5B9BD5",      # dorsal
         "SHH":  "#8E6FA8",      # ventral
         "XAV":  "#6E9B5A",      # anterior
         "POST": "#D98A7E"}      # posterior: CHIR, FGF8 and RA share one colour

TRAIN, HELD, MIXED, OTHER_BG, NO_WELL, NO_CTRL = 0, 1, 2, 3, 4, 5
# A coloured cell is data that the study has; a hatched cell is data that it does not have.
_ABSENT = "#F2F3F4"
FILL = {TRAIN: S.PAL["train"], HELD: S.PAL["held out"], MIXED: S.PAL["mixed"],
        OTHER_BG: _ABSENT, NO_WELL: _ABSENT, NO_CTRL: _ABSENT}
ABSENT_STATES = (OTHER_BG, NO_WELL, NO_CTRL)
STATES = (TRAIN, HELD, MIXED, OTHER_BG, NO_WELL, NO_CTRL)
SQ = "#101010"          # the strength square


def sq_side(v, lo, hi):
    """Side of the inner square, in units of one matrix cell. The area grows linearly with the strength."""
    frac = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    return 0.06 + 0.76 * np.sqrt(frac)


def dose_units(cocktails):
    """Unit of each factor, read from the cocktail names."""
    unit = {}
    for c in cocktails:
        for part in str(c).split("+"):
            m = re.match(r"([A-Za-z0-9]+)_([\d.]+)\s*(\S*)$", part)
            if m and m.group(3):
                unit.setdefault(m.group(1), set()).add(m.group(3))
    for k, v in unit.items():
        assert len(v) == 1, f"{k} carries more than one unit: {v}"
    return {k: next(iter(v)) for k, v in unit.items()}


def cell_state(members, train, in_bg, usable):
    """State of one matrix cell in one induction background.

    `usable` is the set of cocktails that have a same-plate control in THIS background. A plate carries one
    induction background, so this is a property of the (cocktail, background) pair.
    """
    if not members:
        return NO_WELL
    here = [c for c in members if c in in_bg]
    if not here:
        return OTHER_BG
    use = [c for c in here if c in usable]
    if not use:
        return NO_CTRL
    k = sum(c in train for c in use)
    return TRAIN if k == len(use) else (HELD if k == 0 else MIXED)


def cell_strength(members, bg_strength, bg_cells):
    """Mean strength over the cocktails of the cell in this background, weighted by the number of cells."""
    here = [c for c in members if c in bg_strength]
    if not here:
        return np.nan
    w = np.array([bg_cells[c] for c in here], dtype=float)
    return float(np.average([bg_strength[c] for c in here], weights=w))


def group_spans(items, key):
    out = []
    for j, it in enumerate(items):
        if out and out[-1][0] == key(it):
            out[-1][2] = j
        else:
            out.append([key(it), j, j])
    return [(n, a, b) for n, a, b in out]


def draw_matrix(ax, rows, cols, state, strength, lo, hi, box, label, xticks=False):
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    for i in range(len(rows)):
        for j in range(len(cols)):
            s = state[i, j]
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=FILL[s], ec="none",
                                   zorder=1))
            if s in ABSENT_STATES:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="//",
                                       edgecolor="0.68", linewidth=0.0, zorder=2))
            v = strength[i, j]
            if np.isfinite(v):
                side = sq_side(v, lo, hi)
                ax.add_patch(Rectangle((j - side / 2, i - side / 2), side, side,
                                       fc=SQ, ec="none", alpha=0.62, zorder=3))
    if box is not None:
        i0, i1, j0, j1 = box
        ax.add_patch(Rectangle((j0 - .5, i0 - .5), j1 - j0 + 1, i1 - i0 + 1, fill=False,
                               edgecolor="#c8102e", linewidth=1.0, zorder=6))
    # white lines between cells
    for j in range(len(cols) + 1):
        ax.plot([j - .5, j - .5], [-0.5, len(rows) - 0.5], lw=0.55, color="white",
                zorder=4, solid_capstyle="butt")
    for i in range(len(rows) + 1):
        ax.plot([-0.5, len(cols) - 0.5], [i - .5, i - .5], lw=0.55, color="white",
                zorder=4, solid_capstyle="butt")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["CTRL" if r[0] == "CTRL" else f"{r[2]:g}" for r in rows],
                       color=S.INK)
    if xticks:
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["" if not c[3] else "/".join(f"{v:g}" for v in c[3])
                            for c in cols], rotation=90, color=S.INK)
    else:
        ax.set_xticks([])
    ax.tick_params(length=1.6, width=0.6, pad=1.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # name of the background, centred above its matrix
    ax.text((len(cols) - 1) / 2, -0.75, label, ha="center", va="bottom", color=S.INK,
            fontweight="bold")


def draw_row_band(ax, rows, units):
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for name, a, b in group_spans(rows, lambda r: r[0]):
        if name == "CTRL":
            continue
        ax.add_patch(Polygon([(0.38, a - .45), (0.58, b + .45), (0.38, b + .45)],
                             closed=True, fc=MORPH[name], ec="none", alpha=0.85))
        u = units.get(name, "").replace("uM", "µM")
        ax.text(0.17, (a + b) / 2, f"{name}\n({u})", ha="center", va="center",
                rotation=90, color=S.INK, linespacing=1.0)


def draw_col_band(ax, cols):
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for name, a, b in group_spans(cols, lambda c: c[0]):
        if name == "CTRL":          # the control column has no bar; its tick label names it
            continue
        colour = MORPH["XAV"] if name == "XAV" else MORPH["POST"]
        width = b - a + 1
        if width < 2:
            # a wedge needs at least two doses; a group of one column gets a bar
            ax.add_patch(Rectangle((a - .45, 0.62), width - 0.10, 0.30,
                                   fc=colour, ec="none", alpha=0.85))
        else:
            ax.add_patch(Polygon([(a - .45, 0.62), (b + .45, 0.62), (b + .45, 0.92)],
                                 closed=True, fc=colour, ec="none", alpha=0.85))
        # horizontal name; a two-factor name wraps at the plus sign
        ax.text((a + b) / 2, 0.52, name.replace("+", "\n+\n"),
                ha="center", va="top", color=S.INK, linespacing=1.15)


def draw_size_key(ax, lo, hi, cell_in):
    """Two reference squares at the cell size of the matrix."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    vals = [hi / 2, hi]
    xs = [0.30, 0.74]
    sizes = [(sq_side(v, lo, hi) * cell_in * 72.0) ** 2 for v in vals]
    ax.scatter(xs, [0.52] * len(vals), s=sizes, marker="s", c=SQ, alpha=0.62,
               linewidths=0, clip_on=False)
    for x, v in zip(xs, vals):
        ax.text(x, 0.14, f"{v:.0f}", ha="center", va="top", color=S.INK)
    ax.text(0.0, 1.00, "perturbation strength", ha="left", va="bottom", color=S.MUTED)


def main():
    st = pd.read_csv(STRENGTH)
    assert set(st["background"]) == {"NGN2", "ASCL1"}
    cocktails = sorted(st["cocktail"].unique())                # all cocktails of the screen
    doses = pd.DataFrame([A.parse(c) for c in cocktails], index=cocktails)
    assert (doses["PM"] == 0).all(), "PM varies; it would need its own axis"
    all_cocktails, all_doses = list(cocktails), doses.copy()   # before any filter
    assert len(cocktails) == 206, f"expected 206 cocktails, found {len(cocktails)}"
    assert len(set(st[st.background == "NGN2"].cocktail)) == 206 and \
           len(set(st[st.background == "ASCL1"].cocktail)) == 118

    # A cocktail is present in a background if it has a strength there, which needs a same-plate control.
    bg_present, bg_strength, bg_cells = {}, {}, {}
    for bg, _ in BG:
        k = st[st.background == bg]
        ok = k[k.strength.notna()]
        bg_present[bg] = set(ok.cocktail)
        bg_strength[bg] = dict(zip(ok.cocktail, ok.strength))
        bg_cells[bg] = dict(zip(ok.cocktail, ok.n_cells))

    # usable = has a same-plate control in at least one background; only these cocktails are in the study
    usable = set().union(*(set(bg_strength[bg]) for bg, _ in BG))
    pool = sorted(usable)
    dropped = [c for c in cocktails if c not in usable]
    cocktails = [c for c in cocktails if c in usable]
    doses = doses.loc[cocktails]
    units = dose_units(cocktails)
    print(f"{len(pool)} of {len(all_cocktails)} cocktails have a same-plate control; "
          f"{len(dropped)} have none in any background and are not drawn")
    tr, _, _ = A.train_split(pool, doses.loc[pool])
    train, tag = set(tr), "v3 split"
    rows, cols, members = A.build_grid(doses)
    ri = [i for i, r in enumerate(rows) if r[0] == "SHH"]
    ci = [j for j, c in enumerate(cols) if c[0] == "FGF8"]
    # The red box marks the SHH x FGF8 block. Count how many of its cocktails are still in the study.
    _, _, shh_fgf8_all = A.train_split(all_cocktails, all_doses)
    n_box = {bg: len([c for c in shh_fgf8_all if c in bg_strength[bg]]) for bg, _ in BG}
    print(f"SHH x FGF8 cocktails: {len(shh_fgf8_all)} in the screen; kept with a same-plate "
          f"control: {n_box['NGN2']} in iGlut, {n_box['ASCL1']} in iGABA")

    state, strength = {}, {}
    for bg, _ in BG:
        Sx = np.full((len(rows), len(cols)), NO_WELL, dtype=int)
        Vx = np.full((len(rows), len(cols)), np.nan)
        for i in range(len(rows)):
            for j in range(len(cols)):
                mem = members.get((i, j), [])
                Sx[i, j] = cell_state(mem, train, bg_present[bg], set(bg_strength[bg]))
                Vx[i, j] = cell_strength(mem, bg_strength[bg], bg_cells[bg])
        # every coloured cell carries a strength, and every other cell does not
        coloured = np.isin(Sx, [TRAIN, HELD, MIXED])
        assert (np.isfinite(Vx) == coloured).all()
        state[bg], strength[bg] = Sx, Vx
    allv = np.concatenate([strength[b][np.isfinite(strength[b])] for b, _ in BG])
    lo, hi = 0.0, float(np.ceil(allv.max()))       # the scale starts at 0 = no effect

    grid_kw = dict(width_ratios=[0.135, 1.0], height_ratios=[1.0, 1.0, 0.34, 0.34],
                   wspace=0.02, hspace=0.40)
    fig = plt.figure(figsize=(5.60, 3.55))
    inner = fig.add_gridspec(4, 2, **grid_kw)
    for k, (bg, short) in enumerate(BG):
        axm = fig.add_subplot(inner[k, 1])
        axr = fig.add_subplot(inner[k, 0])
        box = (min(ri), max(ri), min(ci), max(ci)) if bg == "NGN2" else None
        n = {s: int((state[bg] == s).sum()) for s in STATES}
        draw_matrix(axm, rows, cols, state[bg], strength[bg], lo, hi, box,
                    f"{short}  ({bg})", xticks=(bg == "ASCL1"))
        draw_row_band(axr, rows, units)
        print(f"{short} ({bg}): {n[TRAIN]} train, {n[MIXED]} mixed, {n[HELD]} held out, "
              f"{n[OTHER_BG]} other background only, {n[NO_CTRL]} no same-plate control, "
              f"{n[NO_WELL]} no well")
    axc = fig.add_subplot(inner[3, 1])
    draw_col_band(axc, cols)
    fig.canvas.draw()
    bb = axm.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    cell_in = bb.width / len(cols)
    nbg = {bg: {s: int((state[bg] == s).sum()) for s in STATES} for bg, _ in BG}
    assert all(n[MIXED] == 0 for n in nbg.values()), "a matrix cell is partly in training"
    handles = [Patch(fc=FILL[TRAIN], label=f"in training ({nbg['NGN2'][TRAIN]} / "
                                           f"{nbg['ASCL1'][TRAIN]})"),
               Patch(fc=FILL[HELD], label=f"held out, scored ({nbg['NGN2'][HELD]} / "
                                          f"{nbg['ASCL1'][HELD]})"),
               Patch(fc=_ABSENT, ec="0.68", lw=0.0, hatch="//",
                     label=(f"no paired data "
                            f"({sum(nbg['NGN2'][k] for k in ABSENT_STATES)} / "
                            f"{sum(nbg['ASCL1'][k] for k in ABSENT_STATES)})")),
               Patch(fc="none", ec="#c8102e", lw=1.0,
                     label="SHH × FGF8, held out on purpose")]

    # Horizontal group names can overlap. An overlapping pair is pushed apart, each name by half of the overlap
    # plus a small margin, measured from what was drawn.
    def _boxes():
        fig.canvas.draw()
        rr = fig.canvas.get_renderer()
        return sorted(((t, t.get_window_extent(renderer=rr)) for t in axc.texts),
                      key=lambda p: p[1].x0)
    px_per_col = (axc.transData.transform((1, 0))[0]
                  - axc.transData.transform((0, 0))[0])
    for _ in range(4):
        moved = False
        boxes = _boxes()
        for (t1, b1), (t2, b2) in zip(boxes, boxes[1:]):
            if b1.x1 > b2.x0:
                push = ((b1.x1 - b2.x0) / 2 + 0.02 * px_per_col) / px_per_col
                t1.set_x(t1.get_position()[0] - push)
                t2.set_x(t2.get_position()[0] + push)
                moved = True
        if not moved:
            break
    for (t1, b1), (t2, b2) in zip(_boxes(), _boxes()[1:]):
        if b1.x1 > b2.x0:
            print(f"  WARNING: the co-treatment names "
                  f"'{t1.get_text().replace(chr(10), ' ')}' and "
                  f"'{t2.get_text().replace(chr(10), ' ')}' still overlap by "
                  f"{(b1.x1 - b2.x0) / fig.dpi:.3f} in after four passes.")

    # One left-aligned column under the matrix: the strength key, then the four classes of matrix cells.
    # Both positions are measured from what was drawn.
    fig.canvas.draw()
    _r3 = fig.canvas.get_renderer()
    _bot = axc.get_window_extent(renderer=_r3).y0
    _low = min((t.get_window_extent(renderer=_r3).y0 for t in axc.texts), default=_bot)
    _y = fig.transFigure.inverted().transform((0, _low))[1]
    _x = axr.get_position().x0
    axk = fig.add_axes([_x, _y - 0.115, 0.15, 0.055])
    draw_size_key(axk, lo, hi, cell_in)
    fig.canvas.draw()
    _kb = min(t.get_window_extent(renderer=fig.canvas.get_renderer()).y0
              for t in axk.texts)
    legend_anchor = (_x, fig.transFigure.inverted().transform((0, _kb))[1] - 0.030)
    fig.legend(handles=handles, frameon=False, ncol=1, loc="upper left",
               bbox_to_anchor=legend_anchor, handlelength=1.1, columnspacing=1.4,
               title=f"matrix cells, iGlut / iGABA  —  {tag}: {len(train)} train "
                     f"and {len(pool) - len(train)} held-out cocktails",
               alignment="left")

    pdf = out("FigureS10", "figS10a_design.pdf")
    fig.savefig(pdf, bbox_inches="tight", transparent=True)
    print(f"{tag}: {len(train)} train and {len(pool) - len(train)} held out, out of the "
          f"{len(pool)} cocktails with a same-plate control")
    print(f"strength scale {lo:.0f} to {hi:.0f}; "
          f"NGN2 median {np.nanmedian(strength['NGN2']):.2f}, "
          f"ASCL1 median {np.nanmedian(strength['ASCL1']):.2f}")
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
