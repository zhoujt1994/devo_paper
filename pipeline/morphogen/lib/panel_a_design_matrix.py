"""Split rules of the morphogen screen (helper module; imported as `A` by the zarr builders and the scorers).

Reduced copy of the script that drew the design matrix: the drawing code is removed, the constants and the split
functions are unchanged. `train_v3` is the deployed split: the control and every single-factor cocktail are in
training, the 16 cocktails with only SHH and FGF8 are held out, and the remaining slots of the 55 training
cocktails are filled across the SHH dose strata by largest remainder with numpy seed 0.

Inputs:  cocktail names (strings such as "BMP4_0ng/ml+CHIR_0.0uM+..."), passed by the caller.
Outputs: none (functions only). Used by the zarr builders and the scorers (methods/4a_01 to 4a_06; the split is
step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
"""
import re

import numpy as np

CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
N_TRAIN, SEED = 55, 0
FACTORS = ["BMP4", "CHIR", "FGF8", "RA", "SHH", "XAV"]     # PM is 0 in all 206 cocktails


def parse(cond):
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


def train_v2(cocktails, n=N_TRAIN, seed=SEED):
    """The deployed split: stratified on SHH dose only. Reproduced from
    build_morphogen_zarr_panel2000.py so the two panels are comparable."""
    strata = {}
    for c in cocktails:
        strata.setdefault(shh_dose(c), []).append(c)
    total = len(cocktails)
    exact = {d: n * len(m) / total for d, m in strata.items()}
    take = {d: int(np.floor(v)) for d, v in exact.items()}
    for d in sorted(strata, key=lambda d: exact[d] - take[d], reverse=True):
        if sum(take.values()) >= n:
            break
        take[d] += 1
    rng = np.random.default_rng(seed)
    out = []
    for d in sorted(strata):
        members = sorted(strata[d])
        if d == 0.0:
            members = [CONTROL] + [c for c in members if c != CONTROL]
            out += members[:1] + list(rng.permutation(members[1:])[: take[d] - 1])
        else:
            out += list(rng.permutation(members)[: take[d]])
    assert CONTROL in out and len(out) == n
    return sorted(out)


def train_v3(cocktails, doses, n=N_TRAIN, seed=SEED):
    """CONTROL and every single-factor cocktail in; the 16 SHH+FGF8 cocktails out."""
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
    assert not (set(out) & set(shh_fgf8)), "an SHH+FGF8 cocktail leaked into train"
    assert set(singles) <= set(out), "a single-factor cocktail is missing from train"
    return sorted(out), singles, shh_fgf8
