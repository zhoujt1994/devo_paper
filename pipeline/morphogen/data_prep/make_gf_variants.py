#!/usr/bin/env python
"""Step 3 of methods/4a_06_morphogen_heldout_dose.md: condition tables used at inference for the cocktails of an unseen-dose case.

Inputs:  <work>/morphogen/datasets/DOSE_embeddings_growth_factor.tsv (step 5 of methods/4a_01_morphogen_panels_design_and_split.md); the zarrs of the case (step 2 of methods/4a_06_morphogen_heldout_dose.md).
Outputs: <work>/morphogen/morph_dose/data/<tag>/gf_cont.tsv, gf_soft.tsv, gf_variants.json. Figure S10F uses the variant `cont`.
Environment: CASE=<FACTOR>:<level>.

What Devo receives for an UNSEEN dose level, and two inference-time alternatives.

DOSE_embeddings_growth_factor.tsv (data_prep/build_gf_dose_embeddings.py) gives each cocktail a row whose first NFEAT dims
are, per factor in BMP4,CHIR,FGF8,PM,RA,SHH,XAV: presence bit, s=log1p(d)/log1p(max d), s^2, and a ONE-HOT over that
factor's dose levels observed across ALL 802 labels (so the held-out level HAS a slot); the row is then unit-normed.
This script first REBUILDS every morphogen row from that recipe and asserts it equals the base table (so the
layout below is the real one, not the docstring's), then for CASE=<F>:<l> writes, for the held-out cocktails only:
  table : the base row, unchanged. Its one-hot slot for (F,l) is never non-zero in training (asserted over every
          training cocktail), so the first-layer weight column it multiplies (vioModel.make_embed nn.Linear) gets
          zero gradient and, with weight_decay 0.0 (devo/script_util.py:15), stays at its random init.
  cont  : the base row with that one-hot coordinate set to 0, NOTHING ELSE changed (no renormalisation): exactly
          the trained part of the input (presence, s, s^2 of F at dose l; all other factors as in the base row).
  soft  : as cont, plus the removed one-hot mass v placed on the neighbouring TRAINING levels of F by linear
          position in log10 dose ((1-w)v on the lower, w v on the upper); for a top level, all of v on the highest
          training level.
Outputs data/<tag>/gf_{cont,soft}.tsv (full tables; non-held-out rows byte-identical) and gf_variants.json.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, re, sys, json
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
sys.path.insert(0, MP.PIPE + "/data_prep")
import build_gf_dose_embeddings as G
F, L = os.environ["CASE"].split(":"); L = float(L)
TAG = f"{F.lower()}{L:g}"
D = (MP.DOSE + f"/data/{TAG}")
src = pd.read_csv(G.OUT, sep="\t", index_col=0)
labels = [str(i) for i in src.index]
parsed = {l: G.parse_doses(l) for l in labels}
morph = [l for l in labels if parsed[l] is not None]
levels = {f: sorted({parsed[l][f] for l in morph}) for f in G.FACTORS}
maxdose = {f: max(levels[f]) for f in G.FACTORS}
off, NFEAT = G.layout(levels)
M = src.values.astype(np.float64)
for l in morph:
    v = G.dose_features(parsed[l], levels, maxdose, off, NFEAT)
    v = v / np.linalg.norm(v)
    i = labels.index(l)
    assert np.allclose(M[i, :NFEAT], v, atol=1e-6) and np.abs(M[i, NFEAT:]).max() == 0, l
print(f"rebuilt all {len(morph)} morphogen rows from the recipe: equal to the shipped table (atol 1e-6); "
      f"NFEAT={NFEAT}; {F} levels {levels[F]}")
col = off[F] + 3 + levels[F].index(L)
train = open(f"{D}/train_cocktails.txt").read().split()
test = open(f"{D}/test_cocktails.txt").read().split()
key = lambda c: f"human_growth_factor_{c}"
ti = [labels.index(key(c)) for c in train]
assert np.all(M[ti, col] == 0), "held-out one-hot slot is active in a training cocktail"
assert np.all(M[[labels.index(key(c)) for c in test], col] > 0)
tr_lv = sorted({parsed[key(c)][F] for c in train} - {0.0})
lo = [d for d in tr_lv if d < L]; hi = [d for d in tr_lv if d > L]
if lo and hi:
    a, b = lo[-1], hi[0]
    w = (np.log10(L) - np.log10(a)) / (np.log10(b) - np.log10(a))
    soft = {a: 1 - w, b: w}
else:
    soft = {lo[-1]: 1.0} if lo else {hi[0]: 1.0}
out = {}
for var in ("cont", "soft"):
    T = M.copy()
    for c in test:
        i = labels.index(key(c))
        v = T[i, col]
        T[i, col] = 0.0
        if var == "soft":
            for d, wt in soft.items():
                T[i, off[F] + 3 + levels[F].index(d)] += wt * v
    other = [i for i in range(len(labels)) if labels[i] not in {key(c) for c in test}]
    assert np.array_equal(T[other], M[other])
    path = f"{D}/gf_{var}.tsv"
    pd.DataFrame(T.astype(np.float32), index=src.index, columns=src.columns).to_csv(path + ".tmp", sep="\t")
    os.replace(path + ".tmp", path)
    chk = pd.read_csv(path, sep="\t", index_col=0)
    assert chk.shape == src.shape and (chk.index == src.index).all()
    out[var] = path
    ex = labels.index(key(test[0]))
    print(f"{var}: {path}; e.g. {test[0]}: {F} block {np.round(T[ex, off[F]:off[F] + 3 + len(levels[F])], 4).tolist()}")
ex = labels.index(key(test[0]))
print(f"table (shipped) {F} block for that cocktail: {np.round(M[ex, off[F]:off[F] + 3 + len(levels[F])], 4).tolist()}")
json.dump(dict(case=f"{F}:{L:g}", held_onehot_col=int(col), levels=levels[F], train_levels=tr_lv,
               soft_weights={str(k): float(v) for k, v in soft.items()}, tables=out,
               table=G.OUT), open(f"{D}/gf_variants.json", "w"), indent=1)
print("GF_VARIANTS_DONE")
