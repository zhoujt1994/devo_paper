"""Step 5 of methods/4a_01_morphogen_panels_design_and_split.md: condition table with numeric dose features for every cocktail.

Inputs:  <work>/morphogen/datasets/GPT_embeddings_growth_factor.tsv (text-embedding table of the Devo project; the index and the
         rows of the labels that are not cocktails are taken from it).
Outputs: <work>/morphogen/datasets/DOSE_embeddings_growth_factor.tsv (read by every Devo run through DEVO_GF_EMBED_PATH).

Growth-factor conditioning table with NUMERIC dose features, drop-in for the
LLM text embedding.

WHY. The text-embedding table (`datasets/GPT_embeddings_growth_factor.tsv`) is a text
embedding of the whole cocktail STRING, so dose is only ever a substring. Measured
on the 27 cocktail families that differ in SHH dose alone:

    SHH=0 vs SHH>0, all other factors identical   cosine 0.9968 (min 0.9925)
    same cocktail, different SHH dose             cosine 0.9970
    two unrelated cocktails                       cosine 0.9821

i.e. "was SHH added" is a SMALLER move in condition space than the ambient
difference between two unrelated cocktails, and the dose levels carry no ordering
(0-vs-15 0.9948, 0-vs-500 0.9946, 15-vs-500 0.9912 -- noise). The signal is not
absent, but a model has to pull it out of 9.9% of the training cells at a
signal-to-noise ratio the text embedding sets, not the biology.

WHAT THIS WRITES. Same index labels, same width (3072 -- `in_dim` is shared with
the stage/species/disease tables in vioModel, so it cannot change), same unit row
norm. Only the content of the morphogen rows changes:

    dims [0, NFEAT)     per-factor numeric dose block, 50 dims total. Per factor:
                          1    presence bit
                          1    s = log1p(dose)/log1p(max dose for that factor), in [0,1]
                          1    s^2
                          L_f  one-hot over that factor's observed dose levels
                        The scalar pair carries ORDER (and lets an unmeasured dose be
                        interpolated); the one-hot makes the measured levels exactly
                        separable. Octave Fourier features were tried first and
                        rejected: sin(2^k*pi*s) and cos(2^k*pi*s) alias at s=1, so the
                        top dose collapsed back onto s=0 (cosine to SHH=0 was 0.934 at
                        500 vs 0.821 at 150 -- non-monotone, the exact failure this
                        table exists to remove).
    dims [NFEAT, 3072)  ZERO for morphogen rows.
                        For the 596 non-morphogen labels (cell-type strings used by
                        the disease/organoid variants, `unknown`, ...) a fixed
                        seeded Johnson-Lindenstrauss projection of their ORIGINAL
                        GPT embedding, so those rows stay mutually distinguishable
                        and this table is a drop-in for any data variant. The
                        morphogen run never touches them.

The dose block alone determines the cocktail exactly, so for morphogen rows it is a
complete representation -- nothing is lost by zeroing the text half.

USE
    export DEVO_GF_EMBED_PATH=.../datasets/DOSE_embeddings_growth_factor.tsv
The dataloader reads that env var in place of the `{llm_model}_...` path, so no
change to the devo package and no other run is affected.

Run: python build_gf_dose_embeddings.py [--check]
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import argparse
import os
import re

import numpy as np
import pandas as pd

DATA = MP.DS
SRC = f"{DATA}/GPT_embeddings_growth_factor.tsv"
OUT = f"{DATA}/DOSE_embeddings_growth_factor.tsv"

# The 7 screen factors, in the order they appear in the cocktail string.
FACTORS = ["BMP4", "CHIR", "FGF8", "PM", "RA", "SHH", "XAV"]
SEED = 0


def parse_doses(label):
    """`human_growth_factor_BMP4_50ng/ml+...+SHH_15uM+XAV_0.0uM` -> {factor: dose}.

    Returns None when the label is not a cocktail string (cell-type labels etc.).
    """
    if "SHH_" not in label or "XAV_" not in label:
        return None
    out = {}
    for f in FACTORS:
        m = re.search(rf"(?:^|[_+]){f}_([0-9.]+)", label)
        if m is None:
            return None
        out[f] = float(m.group(1))
    return out


def layout(levels):
    """Per-factor offsets and the total feature width, given each factor's observed
    dose levels. Returned rather than global so the width follows the data."""
    off, o = {}, 0
    for f in FACTORS:
        off[f] = o
        o += 3 + len(levels[f])
    return off, o


def dose_features(doses, levels, maxdose, off, nfeat):
    """Numeric dose block. `s` is a per-factor log-dose in [0,1], so the four SHH
    levels 15/50/150/500 land at distinct, ORDERED points; the one-hot pins the exact
    measured level."""
    v = np.zeros(nfeat, dtype=np.float64)
    for f in FACTORS:
        d = doses[f]
        o = off[f]
        s = np.log1p(d) / np.log1p(maxdose[f]) if maxdose[f] > 0 else 0.0
        v[o] = 1.0 if d > 0 else 0.0
        v[o + 1] = s
        v[o + 2] = s * s
        v[o + 3 + levels[f].index(d)] = 1.0
    return v


def build():
    src = pd.read_csv(SRC, sep="\t", index_col=0)
    labels = [str(i) for i in src.index]
    dim = src.shape[1]
    assert dim == 3072, f"expected the 3072-d GPT table (in_dim in vioModel), got {dim}"

    parsed = {l: parse_doses(l) for l in labels}
    morph = [l for l in labels if parsed[l] is not None]
    other = [l for l in labels if parsed[l] is None]
    print(f"{len(labels)} labels: {len(morph)} cocktails, {len(other)} non-morphogen")

    levels = {f: sorted({parsed[l][f] for l in morph}) for f in FACTORS}
    maxdose = {f: max(levels[f]) for f in FACTORS}
    for f in FACTORS:
        print(f"  {f:<5} levels: {levels[f]}")
    off, NFEAT = layout(levels)
    print(f"dose block = {NFEAT} dims of {dim}")

    M = np.zeros((len(labels), dim), dtype=np.float64)
    row = {l: i for i, l in enumerate(labels)}
    for l in morph:
        M[row[l], :NFEAT] = dose_features(parsed[l], levels, maxdose, off, NFEAT)

    # Non-morphogen labels keep their identity through a fixed JL projection of the
    # original embedding into the unused tail. Preserves relative geometry far
    # better than truncation, and keeps this table a drop-in for other variants.
    if other:
        rng = np.random.default_rng(SEED)
        tail = dim - NFEAT
        P = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, tail))
        oi = [row[l] for l in other]
        M[oi, NFEAT:] = src.loc[other].values.astype(np.float64) @ P

    n = np.linalg.norm(M, axis=1, keepdims=True)
    assert (n > 0).all(), "a row came out all-zero; every label must be representable"
    M = M / n                                    # unit rows, matching the source table

    out = pd.DataFrame(M.astype(np.float32), index=src.index, columns=src.columns)
    out.to_csv(OUT, sep="\t")
    print(f"wrote {OUT}  {out.shape}")
    return out, parsed, morph


def _families(morph, factor):
    """Cocktails grouped so that within a group only `factor` varies."""
    fam = {}
    for l in morph:
        fam.setdefault(re.sub(rf"(?:^|(?<=[_+])){factor}_[0-9.]+", f"{factor}_*", l), []).append(l)
    return {a: b for a, b in fam.items() if len(b) > 1}


def check(df=None, parsed=None, morph=None):
    """The two properties this table exists to provide, measured the same way as on
    the text table so the numbers are directly comparable.

    1. SHH must not be a SMALLER move than the other factors -- on the text table it
       was below the noise floor.
    2. Cosine to SHH=0 must DECREASE monotonically with dose.
    """
    if df is None:
        df = pd.read_csv(OUT, sep="\t", index_col=0)
        labels = [str(i) for i in df.index]
        parsed = {l: parse_doses(l) for l in labels}
        morph = [l for l in labels if parsed[l] is not None]
    E = df.loc[morph].values.astype(np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    k = {l: i for i, l in enumerate(morph)}

    print("\n1) one-factor-at-a-time cosine (lower = that factor is more visible)")
    per_factor = {}
    for f in FACTORS:
        cs = [float(E[k[a]] @ E[k[b]])
              for members in _families(morph, f).values()
              for i, a in enumerate(members) for b in members[i + 1:]]
        if cs:
            per_factor[f] = float(np.mean(cs))
            print(f"     {f:<5} mean {per_factor[f]:.4f}   (n={len(cs)})")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(morph), (400, 2))
    rand = float(np.mean([float(E[i] @ E[j]) for i, j in pick if i != j]))
    print(f"     {'random':<5} mean {rand:.4f}   (all factors differ)")
    shh_ok = per_factor["SHH"] <= max(v for f, v in per_factor.items() if f != "SHH")
    print(f"     SHH is not the least visible factor: {shh_ok}"
          f"   [text table: SHH 0.9970 vs random 0.9821 -- BELOW the noise floor]")

    print("\n2) SHH dose ordering, cosine to SHH=0 within each family")
    fam = _families(morph, "SHH")
    curves = []
    for members in fam.values():
        m = sorted(members, key=lambda l: parsed[l]["SHH"])
        z = [l for l in m if parsed[l]["SHH"] == 0]
        if not z:
            continue
        curves.append([(parsed[l]["SHH"], float(E[k[z[0]]] @ E[k[l]])) for l in m])
    doses = sorted({d for c in curves for d, _ in c})
    means = {d: float(np.mean([v for c in curves for dd, v in c if dd == d])) for d in doses}
    for d in doses:
        print(f"     SHH={d:>6}  {means[d]:.4f}")
    nz = [means[d] for d in doses if d > 0]
    mono = all(a > b for a, b in zip(nz, nz[1:]))
    print(f"     monotone decreasing over the non-zero doses: {mono}"
          f"   [octave-Fourier attempt: False -- 500 aliased back to 0]")

    ok = shh_ok and mono
    print(f"\nPASS: {ok}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only re-measure an existing table")
    a = ap.parse_args()
    if a.check:
        assert os.path.exists(OUT), f"{OUT} does not exist yet"
        check()
    else:
        df, parsed, morph = build()
        check(df, parsed, morph)
