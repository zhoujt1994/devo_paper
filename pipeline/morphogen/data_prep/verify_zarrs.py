#!/usr/bin/env python
"""Step 1 of methods/4a_02_morphogen_heldout_combinations.md (check): checks of the two training zarrs of that step.

1. The random zarr equals the deployed training zarr of step 6 of methods/4a_01_morphogen_panels_design_and_split.md (expression and all 7 label arrays, every row).
2. The OT zarr has the same frame 1 as the random zarr row by row (same treated cells, groups and counts), and its
   frame 0 is a control of the same plate.
3. Mean Euclidean distance between source and target (1,980 genes, and in the PCA space of the plate), OT against random.
4. The data loader of the Devo package (get_mixed_zarr_dataloader, with the environment of training/run_devo.sh,
   run from <work>/morphogen/ot_pairing/morph/devo) yields rows that match rows of each zarr (200 rows checked).

Inputs:  the zarrs and npz files of step 6 of methods/4a_01_morphogen_panels_design_and_split.md and step 1 of methods/4a_02_morphogen_heldout_combinations.md; DEVO_PKG.
Outputs: none (prints; assertion errors on failure).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys
sys.dont_write_bytecode = True
import numpy as np, zarr
H = MP.OTM
DEP = (MP.DS + "/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr")
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
F = ["stage", "species", "drug", "disease", "growth_factor", "real_cell_type", "neigh_graph"]
zr, zo, zd = (zarr.open(p, mode="r") for p in (f"{H}/data/morph_train_random.zarr", f"{H}/data/morph_train_ot.zarr", DEP))
N = zd["video"].shape[0]
assert zr["video"].shape == zo["video"].shape == zd["video"].shape == (N, 2, 1980)
lab = {}
for k in F:
    a, b, c = zr[k][:], zo[k][:], zd[k][:]
    assert np.array_equal(a, c), f"random != deployed on {k}"
    assert np.array_equal(a[:, 1], b[:, 1]), f"OT frame-1 label differs on {k}"
    lab[k] = np.char.decode(b, "utf-8")
assert (lab["growth_factor"][:, 0] == CONTROL).all() and (lab["real_cell_type"][:, 0] == lab["real_cell_type"][:, 1]).all()
print("labels: random == deployed (7 arrays); OT frame-1 labels == random; OT frame 0 = same-plate CONTROL", flush=True)
dr, do_ = [], []
nsrc_diff = 0
for a in range(0, N, 5000):
    vr, vo, vd = (np.asarray(z["video"][a:a + 5000]) for z in (zr, zo, zd))
    assert np.array_equal(vr, vd), f"random video != deployed at block {a}"
    assert np.array_equal(vr[:, 1], vo[:, 1]), f"OT frame-1 video differs at block {a}"
    nsrc_diff += int((np.abs(vr[:, 0] - vo[:, 0]).sum(1) > 0).sum())
    dr.append(np.sqrt(((vr[:, 0] - vr[:, 1]) ** 2).sum(1)))
    do_.append(np.sqrt(((vo[:, 0] - vo[:, 1]) ** 2).sum(1)))
dr, do_ = np.concatenate(dr), np.concatenate(do_)
print(f"video: random == deployed bitwise ({N} rows); OT frame 1 == random frame 1 bitwise; "
      f"OT frame 0 differs from random in {nsrc_diff} rows", flush=True)
print(f"SANITY source-target Euclid (1980 lognorm): random mean {dr.mean():.3f} median {np.median(dr):.3f} | "
      f"OT mean {do_.mean():.3f} median {np.median(do_):.3f} | OT/random {do_.mean() / dr.mean():.3f}", flush=True)
# PCA-space distance (the OT cost space)
P = np.load(f"{H}/data/prep.npz"); R = np.load(f"{H}/data/rows_random.npz"); O = np.load(f"{H}/data/rows_ot.npz")
assert np.array_equal(R["t"], O["t"])
gp = P["group_plate"][R["g"]]
dpc = {}
for name, cc in (("random", R["c"]), ("ot", O["c"])):
    d = np.zeros(N)
    for p in np.unique(gp):
        m = gp == p
        trow, tpc = P[f"{p}_treat_rows"], P[f"{p}_treat_pc"]
        # random sources may lie outside the <=2000 control subsample: project via nearest stored? no -
        # report PCA distance only for OT and for random rows whose source is in the subsample
        crow, cpc = P[f"{p}_ctrl_rows"], P[f"{p}_ctrl_pc"]
        ic = np.searchsorted(crow, cc[m]); ic = np.clip(ic, 0, len(crow) - 1)
        ok = crow[ic] == cc[m]
        it = np.searchsorted(trow, R["t"][m])
        dd = np.full(m.sum(), np.nan)
        dd[ok] = ((cpc[ic[ok]] - tpc[it[ok]]) ** 2).sum(1)
        d[m] = dd
    dpc[name] = d
print(f"SANITY sq-Euclid in plate PCA50 (rows whose source is in the control subsample): "
      f"random mean {np.nanmean(dpc['random']):.2f} (n={np.isfinite(dpc['random']).sum()}) | "
      f"OT mean {np.nanmean(dpc['ot']):.2f} (n={np.isfinite(dpc['ot']).sum()})", flush=True)
print(f"unique source cells: random {len(np.unique(R['c']))}, OT {len(np.unique(O['c']))}; "
      f"unique treated cells {len(np.unique(R['t']))} (both)", flush=True)

# --- real Devo loader ---
os.chdir(f"{H}/devo")
sys.path.insert(0, os.environ['DEVO_PKG'])
import torch
from devo.dataset import get_mixed_zarr_dataloader
Pj = np.random.RandomState(0).randn(1980, 2)
for name, z in (("random", zr), ("ot", zo)):
    Hh = np.zeros((N, 2, 2))
    for a in range(0, N, 10000):
        Hh[a:a + 10000] = np.asarray(z["video"][a:a + 10000], dtype=np.float64) @ Pj
    L = get_mixed_zarr_dataloader({f"{H}/data/morph_train_{name}.zarr": 1.0}, batch_size=64,
                                  max_len=62, tahoe=False, llm_model="GPT", num_workers=0)
    it = iter(L); seen = 0
    for b in range(4):
        batch = next(it)
        v = batch[0]
        if b == 0:
            print(f"  {name} batch shapes:", [tuple(x.shape) if hasattr(x, 'shape') else type(x).__name__ for x in batch], flush=True)
        v = v.numpy().astype(np.float64)
        for r in range(min(50, v.shape[0])):
            h = v[r, :2] @ Pj
            hit = np.where(np.abs(Hh - h[None]).max((1, 2)) < 1e-4)[0]
            assert len(hit) >= 1, f"{name}: yielded row not in zarr"
            seen += 1
    print(f"LOADER {name}: {seen} yielded rows matched zarr rows", flush=True)
print("VERIFY_PASS", flush=True)
