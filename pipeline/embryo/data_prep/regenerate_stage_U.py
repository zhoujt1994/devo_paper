#!/usr/bin/env python
"""Developmental coordinate U of every stage label: stage_U_label_v2.tsv (step 2 of methods/2_03_embryo_conditions_and_training_data.md).

The model receives the stage as a text embedding and as a scalar U. The first U table of the package (stage_U_label.tsv, step 1 of methods/2_03_embryo_conditions_and_training_data.md)
is replaced here by a strictly monotonic axis that is anchored across species: the same biological milestone has the same U in
mouse, zebrafish and human.

    pluripotent, pre-implantation 0.00-0.10; implantation 0.10-0.15; pre-streak 0.15-0.20; gastrulation begins 0.20-0.25;
    mid and late gastrulation 0.25-0.30; neural plate, 0-4 somites 0.30-0.35; early somitogenesis 0.35-0.42;
    mid somitogenesis 0.42-0.48; limb buds, pharyngula 0.48-0.55; hand and foot plates 0.55-0.62; digit rays 0.62-0.70;
    mid fetal 0.70-0.85; late fetal 0.85-0.95; birth equivalent 0.95-1.05; postnatal 1.05-1.20; adult 1.20 and above;
    dose conditions are kept off the axis (1.50 and above).

Per species, U is a piecewise linear interpolation of the day (or hours post fertilization) between the anchor points below, rounded
to 4 decimals. Only the row labels of the input table are used; its U values are printed next to the new ones for comparison.

Input   $DEVO_PAPER_WORK/embryo/datasets/stage_U_label.tsv      (row labels "<species>_<stage>")
Output  $DEVO_PAPER_WORK/embryo/datasets/stage_U_label_v2.tsv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import re
import numpy as np
import pandas as pd

IN_PATH = WORK / 'embryo' / 'datasets' / 'stage_U_label.tsv'
OUT_PATH = WORK / 'embryo' / 'datasets' / 'stage_U_label_v2.tsv'


def piecewise(x, anchors):
    """anchors: list of (x_anchor, U_anchor), strictly increasing in x.
    Linear interpolation; clamps outside the range to nearest endpoint."""
    xs = np.array([a[0] for a in anchors], dtype=float)
    ys = np.array([a[1] for a in anchors], dtype=float)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    return float(np.interp(x, xs, ys))


# ---------------------------------------------------------------------------
# MOUSE: x = embryonic day. E8.5b is biologically a hair after E8.5a
#  (different scRNA protocol, slightly later snapshot per Cao et al.).
# ---------------------------------------------------------------------------
MOUSE_ANCHORS = [
    (3.5,  0.0500),   # blastocyst
    (4.5,  0.0800),   # peri-implantation
    (5.25, 0.1100),   # egg cylinder early
    (5.5,  0.1300),   # egg cylinder
    (6.25, 0.1700),   # late egg cylinder, pre-streak
    (6.5,  0.1900),   # early streak / gastrulation onset
    (6.75, 0.2100),
    (7.0,  0.2300),   # mid-streak
    (7.25, 0.2500),
    (7.5,  0.2700),   # late streak / neural plate forming
    (7.75, 0.2900),
    (8.0,  0.3200),   # neural plate, ~4 somites
    (8.25, 0.3500),   # ~6–8 somites, headfold
    (8.50, 0.3800),   # ~10 somites (E8.5a)
    (9.5,  0.4500),   # turning, limb buds, ~25 somites
    (10.5, 0.5200),   # limb buds prominent, eye pigmenting
    (11.5, 0.5800),   # digit rays, eyelid forming
    (12.5, 0.6400),   # digit separation, palatal shelves
    (13.5, 0.7000),   # mid-fetal
]


def mouse_U(stage_name):
    s = stage_name.replace('mouse_embryonic day ', '')
    # E8.5b: nominally same calendar day as 8.5a but a slightly later snapshot
    # per the Cao et al. atlas. Bump by a tiny ε to break the tie biologically.
    if s == '8.5b':
        return round(piecewise(8.5, MOUSE_ANCHORS) + 0.0030, 4)
    if s == '8.5a':
        return round(piecewise(8.5, MOUSE_ANCHORS), 4)
    day = float(s)
    return round(piecewise(day, MOUSE_ANCHORS), 4)


# ---------------------------------------------------------------------------
# ZEBRAFISH: x = hours post-fertilization. Develops faster than mouse.
# Anchored at biological events (epiboly, gastrulation, somitogenesis,
# pharyngula) which match mouse anchors at the same U.
# ---------------------------------------------------------------------------
ZF_ANCHORS = [
    (3.3,  0.0500),   # high stage
    (3.8,  0.0700),   # sphere
    (4.3,  0.0900),   # dome
    (4.8,  0.1100),   # 30 % epiboly
    (5.3,  0.1500),   # 50 % epiboly, gastrulation onset
    (6.0,  0.1900),   # shield (mid-gastrulation)
    (7.0,  0.2300),   # 75 % epiboly
    (8.0,  0.2600),   # 90 % epiboly
    (9.0,  0.2900),   # bud (end of gastrulation, 0 somites)
    (10.0, 0.3200),   # 1–3 somites, neurulation
    (11.0, 0.3400),
    (12.0, 0.3600),   # 6–8 somites
    (14.0, 0.3900),   # 10–12 somites
    (18.0, 0.4400),   # 18 somites, organogenesis
    (24.0, 0.5000),   # prim-5, motile, eye pigmenting
]


def zf_U(stage_name):
    hpf = float(stage_name.replace('zebrafish_hours postfertilization ', ''))
    return round(piecewise(hpf, ZF_ANCHORS), 4)


# ---------------------------------------------------------------------------
# HUMAN CARNEGIE: 5 ranges (CS11, 12, 13–14, 15–16, 17–18, 19–20).
# Anchored at somite count and limb morphology to mouse equivalents.
# ---------------------------------------------------------------------------
HUMAN_CS = {
    'human_carnegie stage 11':    0.4000,   # ~24 d, ~13 somites ~ mouse E8.5
    'human_carnegie stage 12':    0.4300,   # ~26 d, ~21 somites ~ mouse E9.0
    'human_carnegie stage 13-14': 0.4700,   # ~30 d, leg buds    ~ mouse E9.5
    'human_carnegie stage 15-16': 0.5200,   # ~35 d, hand plates ~ mouse E10.5
    'human_carnegie stage 17-18': 0.5800,   # ~40 d, finger rays ~ mouse E11.5
    'human_carnegie stage 19-20': 0.6400,   # ~46 d, fingers     ~ mouse E12.5
}


# ---------------------------------------------------------------------------
# HUMAN ORGANOID: in-vitro day. Loose mapping; saturates as maturation slows.
# Calibrated so day 30 ≈ early NPC, day 60 ≈ neurogenesis, day 100 ≈ deep-layer
# cortex, day 200+ ≈ upper layer + glia, day 360+ ≈ near-mature.
# ---------------------------------------------------------------------------
ORGANOID_ANCHORS = [
    (0,    0.0000),   # PSC
    (3,    0.0200),
    (7,    0.0400),
    (11,   0.0700),
    (15,   0.1000),   # neural induction
    (21,   0.1500),
    (28,   0.2000),
    (35,   0.2500),
    (45,   0.3200),
    (55,   0.3800),
    (70,   0.4600),
    (90,   0.5500),
    (105,  0.6000),
    (120,  0.6400),
    (150,  0.7000),
    (180,  0.7500),
    (300,  0.8800),
    (450,  0.9700),
]


def organoid_U(stage_name):
    s = stage_name.replace('human_organoid culture ', '').strip()
    if s == 'short':
        return round(piecewise(50, ORGANOID_ANCHORS), 4)
    if s in ('long', 'late'):
        return round(piecewise(250, ORGANOID_ANCHORS), 4)
    if s in ('nan', '', 'NaN'):
        return round(piecewise(60, ORGANOID_ANCHORS), 4)  # mid-default
    m = re.match(r'day\s+(\d+)', s)
    if m:
        d = int(m.group(1))
        return round(piecewise(d, ORGANOID_ANCHORS), 4)
    raise ValueError(f'unparsed organoid stage: {stage_name!r}')


# ---------------------------------------------------------------------------
# Special tokens — kept off the developmental axis on purpose, so they don't
# pollute interpolation. Doses are perturbation conditions, not time.
# ---------------------------------------------------------------------------
SPECIAL = {
    'human_matured':         1.0500,   # post-natal/adult anchor
    'human_dose_0_control':  1.5000,
    'human_dose_1_low':      1.6000,
    'human_dose_2_mid':      1.7000,
    'human_dose_3_high':     1.8000,
}


def assign(stage_name):
    if stage_name in SPECIAL:
        return SPECIAL[stage_name]
    if stage_name.startswith('mouse_embryonic day '):
        return mouse_U(stage_name)
    if stage_name.startswith('zebrafish_hours postfertilization '):
        return zf_U(stage_name)
    if stage_name.startswith('human_carnegie stage '):
        return HUMAN_CS[stage_name]
    if stage_name.startswith('human_organoid culture'):
        return organoid_U(stage_name)
    raise ValueError(f'no rule for {stage_name!r}')


def main():
    src = pd.read_csv(IN_PATH, sep='\t', index_col=0)
    new = pd.DataFrame({'U': [assign(n) for n in src.index]}, index=src.index)
    new.index.name = ''  # match original (no header for index)
    new.to_csv(OUT_PATH, sep='\t')
    print(f'wrote {OUT_PATH}  ({len(new)} stages)')

    # ---------------- diagnostics ----------------
    print('\n=== mouse ===')
    mouse = new[new.index.str.startswith('mouse_embryonic day ')].copy()
    mouse['day'] = mouse.index.map(
        lambda s: float(s.replace('mouse_embryonic day ', '').replace('a', '').replace('b', '')))
    mouse['day_jit'] = mouse.apply(lambda r: r['day'] + (0.005 if r.name.endswith('b') else 0.0), axis=1)
    mouse = mouse.sort_values('day_jit')
    print(mouse[['day_jit', 'U']].to_string())
    deltas = np.diff(mouse['U'].values)
    print(f'  monotonic: {bool((deltas > 0).all())}; min ΔU between adjacent: {deltas.min():.4f}')

    print('\n=== zebrafish ===')
    zf = new[new.index.str.startswith('zebrafish_')].copy()
    zf['hpf'] = zf.index.map(
        lambda s: float(s.replace('zebrafish_hours postfertilization ', '')))
    zf = zf.sort_values('hpf')
    print(zf[['hpf', 'U']].to_string())
    deltas = np.diff(zf['U'].values)
    print(f'  monotonic: {bool((deltas > 0).all())}; min ΔU between adjacent: {deltas.min():.4f}')

    print('\n=== human carnegie ===')
    cs = new[new.index.str.startswith('human_carnegie stage ')].copy()
    print(cs.sort_values('U').to_string())

    print('\n=== human organoid (day-numeric only, sorted) ===')
    org = new[new.index.str.startswith('human_organoid culture day ')].copy()
    org['day'] = org.index.map(lambda s: int(re.search(r'day\s+(\d+)', s).group(1)))
    org = org.sort_values('day')
    print(org[['day', 'U']].to_string())
    deltas = np.diff(org['U'].values)
    print(f'  non-decreasing: {bool((deltas >= 0).all())}; '
          f'min adjacent ΔU: {deltas.min():.4f}; '
          f'#strictly-equal pairs: {(deltas == 0).sum()}')

    # ---- Cross-species anchor sanity ----
    print('\n=== cross-species anchor check (gastrulation–early organogenesis) ===')
    pairs = [
        ('mouse_embryonic day 6.75', 'zebrafish_hours postfertilization 6'),    # gastrulation
        ('mouse_embryonic day 7.5',  'zebrafish_hours postfertilization 8'),    # late streak / 90% epiboly
        ('mouse_embryonic day 8',    'zebrafish_hours postfertilization 10'),   # neural plate / 1–3 somites
        ('mouse_embryonic day 9.5',  'zebrafish_hours postfertilization 18'),   # limb buds / 18 somites
        ('mouse_embryonic day 10.5', 'human_carnegie stage 13-14'),             # limb buds
        ('mouse_embryonic day 11.5', 'human_carnegie stage 17-18'),             # finger rays
        ('mouse_embryonic day 12.5', 'human_carnegie stage 19-20'),             # digit separation
    ]
    for a, b in pairs:
        ua, ub = float(new.loc[a, 'U']), float(new.loc[b, 'U'])
        print(f'  {a:40s} U={ua:.4f}   {b:42s} U={ub:.4f}   |Δ|={abs(ua-ub):.4f}')

    # ---- Heldout-target distinguishability ----
    print('\n=== heldout vs neighbor distinguishability (mouse) ===')
    for ho, lo, hi in [
        ('mouse_embryonic day 6.75', 'mouse_embryonic day 6.5', 'mouse_embryonic day 7'),
        ('mouse_embryonic day 7.75', 'mouse_embryonic day 7.5', 'mouse_embryonic day 8'),
        ('mouse_embryonic day 8.25', 'mouse_embryonic day 8',   'mouse_embryonic day 8.5a'),
        ('mouse_embryonic day 8.5a', 'mouse_embryonic day 8.25','mouse_embryonic day 9.5'),
        ('mouse_embryonic day 13.5', 'mouse_embryonic day 12.5', None),
    ]:
        u_ho = float(new.loc[ho, 'U'])
        u_lo = float(new.loc[lo, 'U']) if lo else None
        u_hi = float(new.loc[hi, 'U']) if hi else None
        old_ho = float(src.loc[ho, 'U'])
        old_lo = float(src.loc[lo, 'U']) if lo else None
        old_hi = float(src.loc[hi, 'U']) if hi else None
        print(f'  {ho.replace("mouse_embryonic day ","E"):>6}: '
              f'new U={u_ho:.4f}  (lo={u_lo}, hi={u_hi}); '
              f'old U={old_ho}  (lo={old_lo}, hi={old_hi})')


if __name__ == '__main__':
    main()
