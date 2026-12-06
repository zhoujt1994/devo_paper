#!/usr/bin/env python
"""Check of the files of one unseen-dose case before training (steps 2 and 3 of methods/4a_06_morphogen_heldout_dose.md): the
held-out level is absent from training; 800 pairs per group in training and at most 400 distinct cells per group
in test; no treated cell in both; frame 0 is a control of the same plate; the OT zarr has the treated cells of the
random zarr; the condition tables differ from the base table only in the held-out rows.

Inputs:  <work>/morphogen/morph_dose/data/<tag>/*. Environment: CASE=<FACTOR>:<level>.
Outputs: none (prints; assertion errors on failure).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys, re, json
sys.dont_write_bytecode = True
import numpy as np, pandas as pd, zarr
sys.path.insert(0, MP.LIB)
import panel_a_design_matrix as A
F, L = os.environ["CASE"].split(":"); L = float(L); TAG = f"{F.lower()}{L:g}"
D = (MP.DOSE + f"/data/{TAG}")
dec = lambda z, k: np.char.decode(np.asarray(z[k][:]), "utf-8")
zr, zo, zt = (zarr.open(f"{D}/{n}.zarr", mode="r") for n in ("train_random", "train_ot", "test"))
train = set(open(f"{D}/train_cocktails.txt").read().split()); test = set(open(f"{D}/test_cocktails.txt").read().split())
for name, z in (("train_random", zr), ("train_ot", zo), ("test", zt)):
    gf, pl = dec(z, "growth_factor"), dec(z, "real_cell_type")
    v = z["video"]
    assert v.shape[1:] == (2, 1980) and v.shape[0] == gf.shape[0], (name, v.shape)
    assert (gf[:, 0] == A.CONTROL).all() and (pl[:, 0] == pl[:, 1]).all(), name
    c1 = set(gf[:, 1])
    if name == "test":
        assert c1 == test and all(A.parse(c)[F] == L for c in c1), name
        g = pd.Series(1, index=pd.MultiIndex.from_arrays([gf[:, 1], pl[:, 1]])).groupby(level=[0, 1]).size()
        assert g.max() <= 400
    else:
        assert c1 == train - {A.CONTROL} and not any(A.parse(c)[F] == L for c in c1), name
        g = pd.Series(1, index=pd.MultiIndex.from_arrays([gf[:, 1], pl[:, 1]])).groupby(level=[0, 1]).size()
        assert (g == 800).all(), name
    print(f"{name}: {v.shape}, {len(c1)} cocktails, {len(g)} groups, plates {sorted(set(pl[:, 0]))}")
for k in ("growth_factor", "real_cell_type", "stage", "species", "drug", "disease"):
    assert np.array_equal(dec(zr, k), dec(zo, k)), k
R, O = np.load(f"{D}/rows_random.npz"), np.load(f"{D}/rows_ot.npz")
assert np.array_equal(R["t"], O["t"])
rng = np.random.default_rng(0)
for i in rng.choice(zr["video"].shape[0], 300, replace=False):
    assert np.array_equal(zr["video"][i, 1], zo["video"][i, 1]), i
frac_same = (R["c"] == O["c"]).mean()
T = np.load(f"{D}/rows_test.npz")
assert len(np.unique(T["t"])) == len(T["t"]), "test treated cells not distinct"
assert not (set(R["t"]) & set(T["t"])), "a treated cell in both train and test"
Bz = np.load(f"{D}/basis.npz")
assert Bz["V"].shape == (1980, 200) and Bz["mean"].shape == (1980,)
gv = json.load(open(f"{D}/gf_variants.json"))
st = pd.read_csv(f"{D}/ot_group_stats.csv")
print(f"OT: {len(st)} groups, all converged {st.converged.all()}, eff partners median {st.eff_partners_median.median():.1f}; "
      f"OT source == random source in {100 * frac_same:.2f}% rows; basis V {Bz['V'].shape}; gf variants {list(gv['tables'])}")
assert st.converged.all()
print("VERIFY_OK", TAG)
