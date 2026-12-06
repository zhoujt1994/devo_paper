#!/usr/bin/env python
"""Cells and wild-type time trajectories of the mouse cortex atlas (step 4 of methods/3_06_asd_mouse_cortex_data.md).

  CELLS    cortex nuclei of E14.5, P4, P14. Raw counts restricted to the 1,925-gene panel (mouse orthologs in the gene order
           of the model; 4 genes absent = 0), normalised to 1e4 per cell AFTER the restriction, log1p. Asserted: expm1 row
           sum = 1e4.
  HOLD-OUT one animal per (stage, genotype), wild type included, is drawn (seeded choice among animals with >= 300 nuclei)
           and is withheld from the trajectories. The withheld wild-type animals supply the source cells of the token
           inference (build_wt_heldout_mask.py).
  TIME     wild type only, 3 frames E14.5 -> P4 -> P14. Two couplings (consecutive stages, tau_a 0.95, solver of
           build_disease_ot.solve_pair, at most 12,000 cells per stage); a trajectory = uniform E14.5 cell, then one draw
           per coupling row; 60,000 trajectories. disease is `healthy` and growth_factor is `unknown` on every frame.
The original script went on to build wild-type-to-mutant pairs (zarrs schwarz_mut_S, _G1, _G2) after the outputs below were
written. No model of the paper reads them, so that part is not kept; it came after every random draw of the kept part.

Inputs   SP.H/panel/<tag>_panel_counts.mtx, <tag>_meta.csv (convert_panel.R)
Outputs  SP.H/build/cells.npz (X, tag, genotype, sample, ct, cls, held, sex), SP.H/build/heldout_animals.json,
         SP.H/build/build_stats.csv, SP.ZARR/schwarz_time.zarr
Environment: moscot and JAX on a GPU (launcher run_build_schwarz.sh). Resources used: 1 GPU, 16 GB, 10 minutes (with the
removed part).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import argparse
import json
import os
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

H = str(SP.H)
DS = str(SP.ZARR)
STAGES = {"cx_e14": "embryonic day 14.5", "cx_p4": "postnatal day 4", "cx_p14": "postnatal day 14"}
N_TRAJ, MAX_OT, MIN_HOLD = 60000, 12000, 300


def load_cells():
    X, M = [], []
    for tag, st in STAGES.items():
        m = sio.mmread(f"{H}/panel/{tag}_panel_counts.mtx").tocsc().astype(np.float64)
        lib = np.asarray(m.sum(0)).ravel(); ok = lib > 0
        x = np.log1p((m @ sp.diags(1e4 / np.where(ok, lib, 1.0))).T.toarray()).astype(np.float32)
        meta = pd.read_csv(f"{H}/panel/{tag}_meta.csv", low_memory=False)[["sample", "genotype", "sex", "final_annotation", "final_annotation_class"]]
        meta["tag"] = tag; meta["stage"] = st
        X.append(x[ok]); M.append(meta[ok].reset_index(drop=True))
        print(f"  {tag}: {ok.sum():,} nuclei ({(~ok).sum()} with no panel counts dropped)", flush=True)
    X = np.vstack(X); M = pd.concat(M, ignore_index=True)
    rs = np.expm1(X[::997].astype(np.float64)).sum(1); assert np.allclose(rs, 1e4, rtol=1e-4), (rs.min(), rs.max())
    return X, M


def holdout(M, rng):
    held = {}
    for (tag, g), d in M.groupby(["tag", "genotype"]):
        n = d.groupby("sample").size(); cand = sorted(n.index[n >= MIN_HOLD])
        assert len(cand) >= 1 and n.shape[0] >= 3, (tag, g, n.to_dict())
        held[f"{tag}|{g}"] = str(rng.choice(cand))
    return held


def write(path, video, stage, disease, rct):
    import zarr
    from zarr.storage import LocalStore
    n, T = video.shape[:2]
    rs = np.expm1(video[:256].astype(np.float64).reshape(-1, video.shape[-1])).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3), (rs.min(), rs.max())
    store = LocalStore(path); root = zarr.group(store=store, overwrite=True)
    comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)
    root.create_array("video", data=video, chunks=(64, T, video.shape[2]), compressor=comp)
    full = lambda v: np.full((n, T), v)
    for name, arr in (("stage", stage), ("species", full("mouse")), ("drug", full("none")), ("disease", disease),
                      ("growth_factor", full("unknown")), ("real_cell_type", rct), ("neigh_graph", full("none"))):
        root.create_array(name, data=np.char.encode(np.asarray(arr, dtype=str), "ascii", "replace"), chunks=(64, T))
    zarr.consolidate_metadata(store)
    print(f"  wrote {path} {video.shape}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); a = ap.parse_args()
    from build_disease_ot import solve_pair
    rng = np.random.default_rng(42)
    os.makedirs(f"{H}/build", exist_ok=True); os.makedirs(DS, exist_ok=True)
    X, M = load_cells()
    held = holdout(M, rng); json.dump(held, open(f"{H}/build/heldout_animals.json", "w"), indent=1)
    M["held"] = [held[f"{t}|{g}"] == s for t, g, s in zip(M.tag, M.genotype, M["sample"])]
    np.savez_compressed(f"{H}/build/cells.npz", X=X, tag=M.tag.values.astype(str), genotype=M.genotype.values.astype(str), sample=M["sample"].values.astype(str),
                        ct=M.final_annotation.values.astype(str), cls=M.final_annotation_class.values.astype(str), held=M.held.values, sex=M.sex.values.astype(str))
    print(f"cells {X.shape}; held-out nuclei {int(M.held.sum()):,} in {len(held)} animals", flush=True)
    tr = ~M.held.values
    idx = lambda tag, g: np.where((M.tag.values == tag) & (M.genotype.values == g) & tr)[0]
    sub = lambda i: rng.choice(i, min(MAX_OT, len(i)), replace=False)
    ct = M.final_annotation.values.astype(str); cls = M.final_annotation_class.values.astype(str)
    stats = []
    # ---- TIME: wild type, 3 frames
    tags = list(STAGES); w = [sub(idx(t, "WT")) for t in tags]
    tms = []
    for k in (0, 1):
        tm, mode = solve_pair(X[w[k]], X[w[k + 1]], tau_a=0.95); tms.append(tm)
        print(f"  [time] {tags[k]} -> {tags[k + 1]}: {tm.shape} {mode}", flush=True)
    s0 = rng.integers(0, len(w[0]), N_TRAJ)
    def step(tm, rows):
        cdf = np.cumsum(tm[rows], axis=1); cdf /= cdf[:, -1:]
        return (rng.random(len(rows))[:, None] > cdf).sum(1).clip(max=tm.shape[1] - 1)
    s1 = step(tms[0], s0); s2 = step(tms[1], s1)
    cells = np.stack([w[0][s0], w[1][s1], w[2][s2]], axis=1)
    for k in (1, 2):
        real = pd.Series(cls[w[k]]).value_counts(normalize=True); got = pd.Series(cls[cells[:, k]]).value_counts(normalize=True)
        tv = 0.5 * (real.sub(got, fill_value=0)).abs().sum()
        stats.append(dict(kind="time", group=tags[k], n=N_TRAJ, tv_trajectory_vs_real_composition=tv)); print(f"  [time] {tags[k]}: composition of trajectories vs real, TV {tv:.3f}", flush=True)
    if not a.dry_run:
        write(f"{DS}/schwarz_time.zarr", X[cells], np.tile([STAGES[t] for t in tags], (N_TRAJ, 1)), np.full((N_TRAJ, 3), "healthy"), ct[cells])
    pd.DataFrame(stats).to_csv(f"{H}/build/build_stats.csv", index=False)
    print("BUILD_SCHWARZ_DONE", flush=True)


if __name__ == "__main__":
    main()
