#!/usr/bin/env python
"""Step 3 of methods/3_01_organoid_atlases_and_trajectories.md: within-study OT couplings and the trajectory zarr of one study.

Solve (as in the embryo pipeline): moscot TemporalProblem on the CCA embedding of step 2 of methods/3_01_organoid_atlases_and_trajectories.md (joint_attr='X_pcaS', policy='sequential',
epsilon=0.005, tau_a=0.95, tau_b=0.99995, uniform marginals); low-rank Sinkhorn (rank=2000, batch_size=3000) when both days have
more than 2,500 cells, full rank otherwise; the coupling is row-normalised.
One pair is solved at a time: all trajectories advance through it by sampling the next cell from the coupling row of the current
cell (numpy generator, seed 42), then the coupling is freed.

Output zarr (N trajectories x T days x 1,925 genes):
  video           log1p(counts / total over the panel * 10,000) of the sampled cell (see modules/organoid_common.py)
  stage           "organoid culture day <D>"; species = human; drug = none; disease = healthy
  real_cell_type  label of the sampled cell; growth_factor = the same label for the first half of the trajectories, "unknown" for
                  the second half
  split           train | heldout per day; src_row = row of the cell in the unfiltered atlas file
and <name>_cttrans.npz with the cell type x cell type transition mass of every pair.

Usage   python precompute_ot_organoid.py --organ <study> --alltime --output_dir <dir>      (environment with moscot and JAX; GPU)
Inputs  CCA files of step 2 of methods/3_01_organoid_atlases_and_trajectories.md; atlas files of step 1 of methods/3_01_organoid_atlases_and_trajectories.md; the gene panel
Output  <dir>/devo_organoid_<study>_ot_alltime_data.zarr   (default dir of the launcher: WORK/organoid_disease/ksweep/datasets_ksweep_hvg)
"""
import os, argparse, time, shutil
import numpy as np, zarr, anndata

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK
import organoid_common as oc
from moscot.problems.time import TemporalProblem

CCA_ROOT = str(WORK / "organoid_disease" / "organoid_cca")
DEFAULT_TAU_A = 0.95


def solve_pair(cca_dir, d1, d2, X1, X2):
    """Fixed-OT coupling (row-normalized) for one consecutive pair, using the fixed-CCA
    joint embedding. Returns C with shape (n1, n2)."""
    cca = np.load(os.path.join(cca_dir, f"integration_day{d1}_day{d2}.npz"), allow_pickle=True)
    # ALLCools returns object-dtype X_corr when the two stages have EQUAL cell counts
    # (both capped at MAX_CELLS_OT) -- numpy quirk of np.array(list, dtype=object) on
    # equal-shape arrays. Values are intact; cast to float.
    Xc1 = np.asarray(cca["X_corr_1"], dtype=np.float32)
    Xc2 = np.asarray(cca["X_corr_2"], dtype=np.float32)
    n1, n2 = len(X1), len(X2)
    assert Xc1.shape[0] == n1 and Xc2.shape[0] == n2, (
        f"CCA/stage cell-count mismatch day{d1}->day{d2}: "
        f"cca=({Xc1.shape[0]},{Xc2.shape[0]}) stage=({n1},{n2})")

    ad = anndata.AnnData(np.vstack([X1, X2]).astype(np.float32))
    ad.obs["day"] = np.array([float(d1)] * n1 + [float(d2)] * n2)
    ad.obsm["X_pcaS"] = np.vstack([Xc1, Xc2]).astype(np.float32)
    tp = TemporalProblem(ad).prepare(time_key="day", joint_attr="X_pcaS", policy="sequential")
    n_min = min(n1, n2)
    solve_kwargs = dict(epsilon=0.005, tau_a=DEFAULT_TAU_A, tau_b=0.99995)
    if n_min > 2500:
        solve_kwargs.update(rank=2000, batch_size=3000)
    tp = tp.solve(**solve_kwargs)
    mode = "rank-2k" if "rank" in solve_kwargs else "full-rank"
    tm = np.array(tp.solutions[(float(d1), float(d2))].transport_matrix, dtype=np.float64)
    rs = np.maximum(tm.sum(axis=1, keepdims=True), 1e-10)
    C = (tm / rs).astype(np.float32)
    del ad, tp, tm
    return C, mode, int(cca["n_anchors"]), n_min


def advance(C, current, heldout_next, rng):
    """Sample next-stage ancestor index for every trajectory through coupling C."""
    if heldout_next is not None and heldout_next.any():
        pm = C.copy()
        pm[:, heldout_next] = 0
        pm = pm / np.maximum(pm.sum(1, keepdims=True), 1e-10)
    else:
        pm = C
    cum = np.cumsum(pm, axis=1)
    rands = rng.random(len(current))
    nxt = np.empty(len(current), np.int64)
    ncol = pm.shape[1]
    for i in range(len(current)):
        src = min(int(current[i]), cum.shape[0] - 1)
        nxt[i] = min(np.searchsorted(cum[src], rands[i]), ncol - 1)
    return nxt


def generate(cfg, organ, n_traj, out_path, seed=42, alltime=False):
    # alltime: chain OT through the FULL day list (training + held-out timepoints), tag each frame's 'split' train/heldout,
    # retain ALL cell types. The single studies have no held-out day, so every frame is tagged train.
    ot_days = oc.alltime_days(organ) if alltime else cfg["ot_days"]
    train_set = set(cfg["training_days"])
    species = cfg["species_label"]
    held_out_cts = cfg.get("held_out_cts", set())
    cca_dir = os.path.join(CCA_ROOT, organ + ("" if oc.COUPLING_SPACE == "panel" else "_hvg"))
    gene_list = np.load(oc.GENE_LIST_PATH, allow_pickle=True)

    # TWO gene spaces, on purpose:
    #   coupling  -> this study's HVGs from the full atlas (what the OT is solved on)
    #   video     -> the 1925 panel, normalised AFTER subsetting (what the model is fed)
    cadata = oc.load_coupling_adata(cfg, ot_days)
    adata = oc.load_organoid_adata(cfg)

    # per-stage cells (deterministic subsample) + held-out CT masks
    per_stage = {}
    for day in ot_days:
        X, ct, src = oc.load_stage_matrix(adata, day, gene_list, config=cfg,
                                          return_src_rows=True)              # video space
        if cadata is not None:
            # already lognormed over the HVG space by load_coupling_adata -- do NOT normalise again
            Xc, ctc = oc.load_stage_matrix(cadata, day, None, config=cfg, already_normed=True)
            assert len(Xc) == len(X), (
                f"day{day}: coupling has {len(Xc)} cells but video has {len(X)} -- the two "
                f"loaders must select the SAME cells or the coupling indexes the wrong rows")
        ho = (np.isin(ct, list(held_out_cts)) if held_out_cts
              else np.zeros(len(ct), bool))
        per_stage[day] = {"X": X, "ct": ct, "ho": ho, "src": src,
                          "Xc": (Xc if cadata is not None else X)}
        print(f"    stage day{day}: {len(ct)} cells", flush=True)

    # The drug slot carries the constant "none" for every unit of the paper (no entry of ORGANOID_CONFIG that the pipeline builds
    # defines a perturbation label).
    drug_label = cfg.get("drug_label", "none")
    assert drug_label == "none", "perturbation labels are not part of the released pipeline"

    ct_trans = []
    T = len(ot_days)
    D = per_stage[ot_days[0]]["X"].shape[1]
    video = np.zeros((n_traj, T, D), np.float32)
    ctf = np.empty((n_traj, T), dtype="U128")
    # src_row[t, f] = the position, in the UNFILTERED h5ad, of the cell emitted at frame f.
    # Written from the SAME index (`current`/`nxt`) that selects video and ctf, so the three
    # cannot disagree. This is what makes a label change (e.g. switching which annotation column
    # feeds real_cell_type / growth_factor) a cheap patch of the built zarr instead of a full OT
    # rebuild: the coupling is solved on expression and never depended on the label.
    srcf = np.zeros((n_traj, T), dtype=np.int64)
    rng = np.random.default_rng(seed)

    # stage 0 (avoid starting on a held-out CT if any)
    d0 = ot_days[0]
    ho0 = per_stage[d0]["ho"]
    if held_out_cts and ho0.any():
        current = rng.choice(np.where(~ho0)[0], size=n_traj, replace=True)
    else:
        current = rng.choice(len(per_stage[d0]["X"]), size=n_traj, replace=True)
    video[:, 0] = per_stage[d0]["X"][current]
    ctf[:, 0] = per_stage[d0]["ct"][current]
    srcf[:, 0] = per_stage[d0]["src"][current]

    for i in range(T - 1):
        d1, d2 = ot_days[i], ot_days[i + 1]
        # solve on the COUPLING space; emit from the video space
        C, mode, na, n_min = solve_pair(cca_dir, d1, d2,
                                        per_stage[d1]["Xc"], per_stage[d2]["Xc"])
        ho2 = per_stage[d2]["ho"] if held_out_cts else None
        nxt = advance(C, current, ho2, rng)
        video[:, i + 1] = per_stage[d2]["X"][nxt]
        ctf[:, i + 1] = per_stage[d2]["ct"][nxt]
        srcf[:, i + 1] = per_stage[d2]["src"][nxt]
        current = nxt
        # CT x CT transition mass, row-normalised: the thing to compare between gene spaces
        _c1, _c2 = per_stage[d1]["ct"], per_stage[d2]["ct"]
        _u1, _u2 = sorted(set(_c1)), sorted(set(_c2))
        _T = np.zeros((len(_u1), len(_u2)))
        _i1 = {c: n for n, c in enumerate(_u1)}; _i2 = {c: n for n, c in enumerate(_u2)}
        for _a in _u1:
            _m = (_c1 == _a)
            if _m.any():
                _T[_i1[_a]] = np.array([C[_m][:, _c2 == _b].sum() for _b in _u2])
        _T = _T / np.maximum(_T.sum(1, keepdims=True), 1e-12)
        ct_trans.append({"d1": d1, "d2": d2, "rows": _u1, "cols": _u2, "T": _T})
        print(f"  Pair {i}: day{d1}->day{d2} solved ({mode}, n_min={n_min}, anchors={na})", flush=True)
        del C

    # growth_factor: first half known (= cell type), second half unknown
    gf = ctf.copy()
    gf[n_traj // 2:, :] = "unknown"

    # write zarr
    if os.path.exists(out_path):
        shutil.rmtree(out_path)
    root = zarr.group(store=zarr.storage.LocalStore(out_path), zarr_format=2)
    wc = 64
    labels = np.array([oc.stage_label(d) for d in ot_days], dtype="S128")
    split_row = np.array(["train" if d in train_set else "heldout" for d in ot_days], dtype="S128")
    va = root.create_array("video", shape=(n_traj, T, D), dtype=np.float32,
                           chunks=(wc, T, D), overwrite=True)
    sa = {k: root.create_array(k, shape=(n_traj, T), dtype="S128", chunks=(wc, T), overwrite=True)
          for k in ["stage", "species", "real_cell_type", "drug", "disease", "growth_factor", "split"]}
    root.create_array("neigh_graph", shape=(n_traj, T, 1), dtype=np.float32,
                      chunks=(wc, T, 1), overwrite=True)
    ra = root.create_array("src_row", shape=(n_traj, T), dtype=np.int64,
                           chunks=(wc, T), overwrite=True)
    wb = 2000
    for s in range(0, n_traj, wb):
        e = min(s + wb, n_traj)
        va[s:e] = video[s:e]
        sa["stage"][s:e] = np.tile(labels, (e - s, 1))
        sa["species"][s:e] = np.full((e - s, T), species, dtype="S128")
        sa["real_cell_type"][s:e] = np.array(ctf[s:e], dtype="S128")
        sa["drug"][s:e] = np.full((e - s, T), drug_label, dtype="S128")
        sa["disease"][s:e] = np.full((e - s, T), "healthy", dtype="S128")
        sa["growth_factor"][s:e] = np.array(gf[s:e], dtype="S128")
        sa["split"][s:e] = np.tile(split_row, (e - s, 1))
        ra[s:e] = srcf[s:e]
        print(f"    wrote {s}-{e}", flush=True)
    np.savez(out_path.replace(".zarr", "_cttrans.npz"),
             **{f"T_{r['d1']}_{r['d2']}": r["T"] for r in ct_trans},
             **{f"rows_{r['d1']}_{r['d2']}": np.array(r["rows"], dtype=object) for r in ct_trans},
             **{f"cols_{r['d1']}_{r['d2']}": np.array(r["cols"], dtype=object) for r in ct_trans})
    print(f"  saved CT-transition matrices for {len(ct_trans)} pairs", flush=True)
    root.attrs["src_h5ad"] = cfg["h5ad"]
    root.attrs["ct_col"] = cfg["ct_col"]
    root.attrs["src_row_note"] = ("src_row[i,f] indexes the UNFILTERED h5ad at src_h5ad; "
                                  "real_cell_type/growth_factor were taken from ct_col at those "
                                  "rows and can be re-derived from any other obs column")
    print(f"  saved {out_path}  (N={n_traj}, T={T}, D={D}, src_row + provenance attrs)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", default="brain")
    ap.add_argument("--n_trajectories", type=int, default=None)
    ap.add_argument("--output_dir", default="datasets_organoid_otfixed")
    ap.add_argument("--alltime", action="store_true",
                    help="Full day chain (training + held-out), per-frame split tag, all CTs. "
                         "Emits devo_organoid_{organ}_ot_alltime_data.zarr.")
    args = ap.parse_args()
    cfg = oc.ORGANOID_CONFIG[args.organ]
    n_traj = args.n_trajectories or cfg["n_trajectories"]
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    ndays = len(oc.alltime_days(args.organ)) if args.alltime else len(cfg["ot_days"])
    print(f"=== fixed-OT organoid: {args.organ} | fixed-CCA + moscot + uniform"
          f"{' | ALLTIME' if args.alltime else ''} ===", flush=True)
    print(f"    {ndays} stages, {n_traj} trajectories", flush=True)
    suffix = "alltime" if args.alltime else "training"
    out = os.path.join(args.output_dir, f"devo_organoid_{args.organ}_ot_{suffix}_data.zarr")
    generate(cfg, args.organ, n_traj, out, alltime=args.alltime)
    print(f"\nDone {args.organ} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
