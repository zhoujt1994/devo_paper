"""Helpers of Figure S10A: parsing of the cocktail names, the training split and the layout of the design matrix.

The split rule (`train_split`): the control and every single-factor cocktail are in training; the 16 cocktails with
only SHH and FGF8 are held out; the remaining training slots, up to 55 cocktails in total, are drawn at random
(seed 0) from the other combinations, allocated across the SHH dose levels by largest remainder.
"""
import re

import numpy as np

CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
N_TRAIN, SEED = 55, 0
FACTORS = ["BMP4", "CHIR", "FGF8", "RA", "SHH", "XAV"]     # PM is 0 in all 206 cocktails

ROW_AXIS = ["BMP4", "SHH"]
COL_SPEC = [("CHIR", ("CHIR",)), ("XAV", ("XAV",)), ("FGF8", ("FGF8",)),
            ("CHIR+FGF8", ("CHIR", "FGF8")), ("RA", ("RA",)), ("RA+CHIR", ("RA", "CHIR"))]


def parse(cond):
    """Cocktail name -> dose of each factor."""
    out = {k: 0.0 for k in FACTORS + ["PM"]}
    for part in str(cond).split("+"):
        m = re.match(r"([A-Za-z0-9]+)_([\d.]+)", part)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def shh_dose(c):
    m = re.search(r"(?:^|[_+])SHH_([0-9.]+)", c)
    return float(m.group(1)) if m else 0.0


def _largest_remainder(strata, n, rng, forced_in, pool):
    """Allocate n picks across strata in proportion to stratum size, forced_in counted first."""
    out = list(forced_in)
    need = n - len(out)
    assert need >= 0, f"forced set ({len(out)}) already exceeds the train count ({n})"
    avail = {d: sorted(c for c in m if c in pool) for d, m in strata.items()}
    total = sum(len(v) for v in avail.values())
    exact = {d: need * len(v) / total for d, v in avail.items() if total}
    take = {d: int(np.floor(v)) for d, v in exact.items()}
    for d in sorted(exact, key=lambda d: exact[d] - take[d], reverse=True):
        if sum(take.values()) >= need:
            break
        take[d] += 1
    for d in sorted(avail):
        out.extend(rng.permutation(avail[d])[: take.get(d, 0)].tolist())
    return sorted(out)


def train_split(cocktails, doses, n=N_TRAIN, seed=SEED):
    """Returns (training cocktails, single-factor cocktails, SHH + FGF8 cocktails)."""
    nz = (doses[FACTORS] > 0).sum(1)
    singles = sorted(doses.index[nz == 1])
    shh_fgf8 = sorted(doses.index[(doses.SHH > 0) & (doses.FGF8 > 0) &
                                  (doses[["BMP4", "CHIR", "RA", "XAV"]] == 0).all(1)])
    forced_in = [CONTROL] + singles
    pool = set(cocktails) - set(forced_in) - set(shh_fgf8)
    strata = {}
    for c in cocktails:
        strata.setdefault(shh_dose(c), []).append(c)
    out = _largest_remainder(strata, n, np.random.default_rng(seed), forced_in, pool)
    assert CONTROL in out and len(out) == n, (len(out), n)
    assert not (set(out) & set(shh_fgf8)), "an SHH+FGF8 cocktail is in training"
    assert set(singles) <= set(out), "a single-factor cocktail is missing from training"
    return sorted(out), singles, shh_fgf8


def build_grid(doses):
    """Place every cocktail at one (row, column) of the design matrix.

    A row is one dose of BMP4 or SHH (or the control row). A column is one dose combination of the other factors
    that the screen contains, so every column holds data and no column merges two recipes.
    Returns (rows, cols, members): members[(i, j)] is the list of cocktails in that matrix cell (exactly one).
    A column is (group name, factors, (first factor, its dose), doses of all its factors).
    """
    col_factors = ("CHIR", "XAV", "FGF8", "RA")

    def row_key(c):
        d = doses.loc[c]
        on = [m for m in ROW_AXIS if d[m] > 0]
        assert len(on) <= 1, f"{c} has more than one row factor: {on}"
        return ("CTRL", None, 0.0) if not on else (on[0], on[0], float(d[on[0]]))

    def col_key(c):
        d = doses.loc[c]
        on = tuple(f for f in col_factors if d[f] > 0)
        if not on:
            return ("CTRL", (), None, ())
        name = next((n for n, facs in COL_SPEC if set(facs) == set(on)), "+".join(on))
        facs = next((facs for n, facs in COL_SPEC if set(facs) == set(on)), on)
        combo = tuple(float(d[f]) for f in facs)
        return (name, facs, (facs[0], combo[0]), combo)

    rk = {c: row_key(c) for c in doses.index}
    ck = {c: col_key(c) for c in doses.index}

    order_r = {"CTRL": 0, **{m: i + 1 for i, m in enumerate(ROW_AXIS)}}
    rows = sorted(set(rk.values()), key=lambda r: (order_r[r[0]], r[2]))
    order_c = {"CTRL": 0, **{n: i + 1 for i, (n, _) in enumerate(COL_SPEC)}}
    cols = sorted(set(ck.values()), key=lambda c: (order_c.get(c[0], 99), c[3]))

    ri = {r: i for i, r in enumerate(rows)}
    ci = {c: j for j, c in enumerate(cols)}
    members = {}
    for c in doses.index:
        members.setdefault((ri[rk[c]], ci[ck[c]]), []).append(c)

    assert {j for _, j in members} == set(range(len(cols))), "a column holds no cocktail"
    assert {i for i, _ in members} == set(range(len(rows))), "a row holds no cocktail"
    assert sum(len(v) for v in members.values()) == len(doses), "a cocktail was not placed"
    worst = max(len(v) for v in members.values())
    assert worst == 1, (f"{sum(1 for v in members.values() if len(v) > 1)} matrix cells "
                        f"hold more than one cocktail, up to {worst}")
    return rows, cols, members
