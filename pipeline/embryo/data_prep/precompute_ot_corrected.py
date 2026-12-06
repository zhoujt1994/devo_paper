#!/usr/bin/env python
"""Optimal transport couplings between consecutive stages and the trajectory zarr (step 2 of methods/2_02_embryo_ot_trajectories.md).

For every consecutive pair of `ot_stages` of a species:
  - the pair is loaded with the CCA-corrected components of step 1 of methods/2_02_embryo_ot_trajectories.md (precompute_ot_moscot_v2_all.load_pair_with_integration;
    at most 20,000 cells per stage, the subsample is fixed per stage name);
  - moscot TemporalProblem on these components, UNIFORM marginals (no growth rates), epsilon 0.005, tau_a per pair (TAU_A_REF,
    0.95 for pairs that are not listed), tau_b 0.99995, no cost scaling; full-rank Sinkhorn when the smaller stage has at most
    2,500 cells, otherwise low rank (rank 2,000, batch size 3,000);
  - the transport matrix is row-normalised to transition probabilities.
Trajectories are sampled as ancestor chains: a start cell at the first stage, then one draw per pair from the row of the current
cell. The expression written per frame is the PROCESSED 1,925-gene vector of exactly the cells that the coupling indexes.

With --only_alltime (the paper's training data) one zarr per species is written that holds ALL stages and ALL cell types:
  video[N, T, 1925] float32, chunks (64, T, 1925); stage, species, real_cell_type, drug ("none"), disease ("healthy"),
  growth_factor, split [N, T] as bytes. `growth_factor` is the cell type label for the first half of the trajectories and "unknown"
  for the second half. `split` is "train" for training stages and "heldout" for the others; the held-out stages and the three
  held-out mouse cell types are removed by the data loader at training time, not here. Generator seed 42.
Without --only_alltime the script writes a training zarr (training stages, held-out cell types masked) and an evaluation zarr; the
paper's models do not use these two.

Input   $DEVO_PAPER_WORK/embryo/datasets/{mouse_data,zebrafish_data,human_data}/, filtered_genes.npy; $DEVO_PAPER_WORK/embryo/e85b/
        $DEVO_PAPER_WORK/embryo/ot/allcools_integrations/pca-cca_rnF/integration_<s1>_<s2>.npz   (step 1 of methods/2_02_embryo_ot_trajectories.md)
Output  <output_dir>/devo_<species>_ot_alltime_data.zarr     (launcher: $DEVO_PAPER_WORK/embryo/zarr/)
Needs   moscot 0.5.0 (JAX, GPU recommended).
Usage   python precompute_ot_corrected.py --species mouse --only_alltime --n_trajectories 400000 --output_dir <dir>
"""
import os, argparse, time, shutil
import numpy as np, scanpy as sc, zarr
import precompute_ot_moscot_v2_all as base
from precompute_ot_moscot_v2_all import TAU_A_REF
from moscot.problems.time import TemporalProblem

# The shared loader reads the CCA integrations of step 1 of methods/2_02_embryo_ot_trajectories.md (base.INTEGRATION_DIR).

# Add E13.5 (future-prediction held-out) to mouse so the EVAL zarr covers E12.5->E13.5.
# It stays out of training_stages -> emitted only in the eval zarr, tagged 'heldout'.
# Requires the E12.5_E13.5 corrected CCA npz (exists) + seurat_object_E13.5_processed.h5ad.
_m = base.SPECIES_CONFIG["mouse"]
if "E13.5" not in _m["ot_stages"]:
    _m["ot_stages"] = _m["ot_stages"] + ["E13.5"]
    _m["stage_times"]["E13.5"] = 13.5

GENE_LIST_PATH = base.GENE_LIST_PATH
_get_ct_col = base._get_ct_col


def stage_label(config, stage):
    """Best-effort text label for any stage (training_labels where defined, else generated)."""
    tl = dict(zip(config["training_stages"], config["training_labels"]))
    if stage in tl:
        return tl[stage]
    t = config["stage_times"][stage]
    sp = config["species_label"]
    if sp == "mouse":
        return f"embryonic day {t:g}"
    if sp == "zebrafish":
        return f"hours postfertilization {t:g}"
    return f"carnegie stage {stage.replace('CS','')}"


def run_all_pairs_corrected(config):
    """moscot solve per consecutive pair on the CCA-corrected components; uniform marginals.
    Returns the row-normalised couplings and, per stage, the cells that the couplings index."""
    ot_stages = config["ot_stages"]; stage_times = config["stage_times"]
    couplings, per_stage_data = {}, {}
    gene_list = np.load(GENE_LIST_PATH, allow_pickle=True)

    for i in range(len(ot_stages) - 1):
        s1, s2 = ot_stages[i], ot_stages[i + 1]
        t1, t2 = stage_times[s1], stage_times[s2]
        print(f"\n  Pair {i}: {s1} -> {s2}", flush=True)
        adata_pair = base.load_pair_with_integration(s1, s2, config, deterministic_stage_idx=True)
        print(f"    Combined: {adata_pair.shape}  X_pcaS std/dim={adata_pair.obsm['X_pcaS'].std(0).mean():.3f}", flush=True)

        tp = TemporalProblem(adata_pair)
        # UNIFORM marginals (no score_genes_for_marginals) -- validated safe, cross-species.
        tp = tp.prepare(time_key='day', joint_attr='X_pcaS', policy='sequential')
        tau_a = TAU_A_REF.get((s1, s2), 0.95)
        # Low-rank Sinkhorn (rank 2,000) for the large, late pairs; full rank only for the small early pairs,
        # where it is exact and a rank >= n_min would be invalid.
        sn = adata_pair.obs['stage_name'].astype(str).values
        n_min = int(min((sn == s1).sum(), (sn == s2).sum()))
        solve_kwargs = dict(epsilon=0.005, tau_a=tau_a, tau_b=0.99995)
        if n_min > 2500:
            solve_kwargs.update(rank=2000, batch_size=3000)
        tp = tp.solve(**solve_kwargs)
        _mode = "rank-2k" if "rank" in solve_kwargs else "full-rank"
        print(f"    Solved (tau_a={tau_a}, {_mode}, n_min={n_min})", flush=True)

        sol = tp.solutions[(t1, t2)]
        tm = np.array(sol.transport_matrix)
        rs = np.maximum(tm.sum(axis=1, keepdims=True), 1e-10)
        couplings[(s1, s2)] = tm / rs

        # per-stage processed (1925-gene) cell data, aligned to the pair subsample (copied from base)
        for stage in [s1, s2]:
            if stage in per_stage_data:
                continue
            if stage in config.get("processed_overrides", {}):
                proc_path = config["processed_overrides"][stage]
            elif "single_file" in config:
                proc_path = os.path.join(config["processed_dir"], config["single_file"])
            else:
                proc_path = os.path.join(config["processed_dir"], config["processed_template"].format(stage=stage))
            a_proc = sc.read_h5ad(proc_path)
            if "single_file" in config:
                a_proc = a_proc[a_proc.obs[config["stage_column"]].astype(str) == stage].copy()
            common = [g for g in gene_list if g in a_proc.var_names]
            X = a_proc[:, common].X
            X = X.toarray() if hasattr(X, 'toarray') else X
            ct = a_proc.obs[_get_ct_col(a_proc.obs)].astype(str).str.lower().values
            # Emit the EXACT cells that the coupling indexes. The coupling subsampled this stage with
            # deterministic_stage_subsample(stage, n, 20000); the raw and the processed files share the cell
            # order, so the same indices select the same cells here.
            idx = base.deterministic_stage_subsample(stage, len(a_proc), 20000)
            X, ct = X[idx], ct[idx]
            # Safety: the emitted cells MUST equal the coupling's cells for this stage
            # (same deterministic idx, raw/processed cell order assumed identical). Verify
            # via the CT vector; fail loudly if raw/processed diverge for some stage.
            ap_ct = adata_pair.obs.loc[adata_pair.obs['stage_name'] == stage,
                                       'cell_type_lower'].astype(str).values
            match = (len(ap_ct) == len(ct)) and float((ap_ct == ct).mean()) > 0.999
            assert match, (f"MISALIGNED emit vs coupling for {stage}: "
                           f"n_emit={len(ct)} n_coupling={len(ap_ct)} "
                           f"ct_match={float((ap_ct==ct).mean()) if len(ap_ct)==len(ct) else 'NA'}")
            per_stage_data[stage] = {'X': X.astype(np.float32), 'ct': ct}

        del adata_pair, tp
    return couplings, per_stage_data


def _sample_chain(couplings, per_stage_data, ot_stages, emit_indices, mask_heldout, held_out_cts,
                  chunk_n, rng):
    """Sample chunk_n ancestor chains; return (video frames, ct frames) for the emit_indices."""
    heldout = {s: (np.isin(per_stage_data[s]['ct'], list(held_out_cts)) if held_out_cts
                   else np.zeros(len(per_stage_data[s]['ct']), bool)) for s in ot_stages}
    s0 = ot_stages[0]
    if mask_heldout and 0 in emit_indices and heldout[s0].any():
        current = rng.choice(np.where(~heldout[s0])[0], size=chunk_n, replace=True)
    else:
        current = rng.choice(len(per_stage_data[s0]['X']), size=chunk_n, replace=True)

    emit = sorted(emit_indices)
    pos = {ot_idx: p for p, ot_idx in enumerate(emit)}
    T = len(emit)
    D = per_stage_data[s0]['X'].shape[1]
    vid = np.zeros((chunk_n, T, D), np.float32)
    ctf = np.empty((chunk_n, T), dtype="U64")
    if 0 in pos:
        vid[:, pos[0]] = per_stage_data[s0]['X'][current]
        ctf[:, pos[0]] = per_stage_data[s0]['ct'][current]

    for pair_idx in range(len(ot_stages) - 1):
        s1, s2 = ot_stages[pair_idx], ot_stages[pair_idx + 1]
        ot_idx = pair_idx + 1
        probs = couplings[(s1, s2)]
        if mask_heldout and (ot_idx in pos) and heldout[s2].any():
            pm = probs.copy(); pm[:, heldout[s2]] = 0
            pm = pm / np.maximum(pm.sum(1, keepdims=True), 1e-10)
        else:
            pm = probs
        cum = np.cumsum(pm, axis=1)
        rands = rng.random(chunk_n)
        nxt = np.zeros(chunk_n, np.int64)
        for i in range(chunk_n):
            src = min(current[i], len(cum) - 1)
            nxt[i] = min(np.searchsorted(cum[src], rands[i]), pm.shape[1] - 1)
        if ot_idx in pos:
            vid[:, pos[ot_idx]] = per_stage_data[s2]['X'][nxt]
            ctf[:, pos[ot_idx]] = per_stage_data[s2]['ct'][nxt]
        current = nxt
    return vid, ctf


def save_zarr(path, couplings, per_stage_data, config, n_traj, emit_indices, mask_heldout,
              labels, split_flags, chunk_size=50000, seed=42):
    ot_stages = config["ot_stages"]; species = config["species_label"]
    held_out_cts = config.get("held_out_cts", set())
    T = len(emit_indices); D = per_stage_data[ot_stages[0]]['X'].shape[1]
    if os.path.exists(path): shutil.rmtree(path)
    root = zarr.group(store=zarr.storage.LocalStore(path), zarr_format=2)
    wc = 64
    video = root.create_array("video", shape=(n_traj, T, D), dtype=np.float32, chunks=(wc, T, D), overwrite=True)
    sarr = {k: root.create_array(k, shape=(n_traj, T), dtype="S128", chunks=(wc, T), overwrite=True)
            for k in ["stage", "species", "real_cell_type", "drug", "disease", "growth_factor", "split"]}
    root.create_array("neigh_graph", shape=(n_traj, T, 1), dtype=np.float32, chunks=(wc, T, 1), overwrite=True)
    rng = np.random.default_rng(seed)
    half = n_traj // 2
    for cs in range(0, n_traj, chunk_size):
        ce = min(cs + chunk_size, n_traj); cn = ce - cs
        vid, ctf = _sample_chain(couplings, per_stage_data, ot_stages, emit_indices,
                                 mask_heldout, held_out_cts, cn, rng)
        stage_chunk = np.tile(np.array(labels, dtype="S128"), (cn, 1))
        split_chunk = np.tile(np.array(split_flags, dtype="S128"), (cn, 1))
        gf = ctf.copy()
        gf[(np.arange(cs, ce) >= half), :] = "unknown"
        wb = 1000
        for s in range(0, cn, wb):
            e = min(s + wb, cn); gsx, gex = cs + s, cs + e
            video[gsx:gex] = vid[s:e]
            sarr["stage"][gsx:gex] = stage_chunk[s:e]
            sarr["species"][gsx:gex] = np.full((e - s, T), species, dtype="S128")
            sarr["real_cell_type"][gsx:gex] = np.array(ctf[s:e], dtype="S128")
            sarr["drug"][gsx:gex] = np.full((e - s, T), "none", dtype="S128")
            sarr["disease"][gsx:gex] = np.full((e - s, T), "healthy", dtype="S128")
            sarr["growth_factor"][gsx:gex] = np.array(gf[s:e], dtype="S128")
            sarr["split"][gsx:gex] = split_chunk[s:e]
        print(f"    {os.path.basename(path)} chunk {cs}-{ce}", flush=True)
    print(f"  saved {path}  (N={n_traj}, T={T}, D={D})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, choices=["mouse", "zebrafish", "human"])
    ap.add_argument("--n_trajectories", type=int, default=400000)
    ap.add_argument("--n_eval", type=int, default=100000)
    ap.add_argument("--output_dir", type=str, default="datasets_corrected")
    ap.add_argument("--only_alltime", action="store_true",
                    help="Emit ONLY the all-timepoint zarr (all stages, ALL CTs retained, "
                         "per-frame split tag) at n_trajectories chains. Skips the "
                         "train/eval zarrs (used for the all-timepoint pretrain).")
    args = ap.parse_args()
    config = base.SPECIES_CONFIG[args.species]
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    print(f"=== corrected OT: {args.species} | fixed-CCA + full-rank + uniform ===", flush=True)

    couplings, per_stage_data = run_all_pairs_corrected(config)

    ot_stages = config["ot_stages"]; training_stages = config["training_stages"]
    train_idx = [ot_stages.index(s) for s in training_stages]
    train_labels = [stage_label(config, ot_stages[i]) for i in train_idx]
    train_split = ["train"] * len(train_idx)

    all_idx = list(range(len(ot_stages)))
    all_labels = [stage_label(config, s) for s in ot_stages]
    all_split = ["train" if s in training_stages else "heldout" for s in ot_stages]

    if args.only_alltime:
        # All-timepoint pretrain data: ALL stages, ALL cell types retained
        # (mask_heldout=False), per-frame split tag, FULL chain count. The
        # dataloader trains on all frames (all-timepoint model) or split=='train'
        # frames only (train-only model, DEVO_TRAIN_SPLIT_ONLY=1).
        print("\n  -> alltime zarr (ALL stages, ALL CTs, split-tagged, n_trajectories)", flush=True)
        save_zarr(os.path.join(args.output_dir, f"devo_{config['species_label']}_ot_alltime_data.zarr"),
                  couplings, per_stage_data, config, args.n_trajectories, all_idx,
                  mask_heldout=False, labels=all_labels, split_flags=all_split)
        print(f"\nDone {args.species} (alltime) in {(time.time()-t0)/60:.1f} min", flush=True)
        return

    print("\n  -> training zarr (held-out masked)", flush=True)
    save_zarr(os.path.join(args.output_dir, f"devo_{config['species_label']}_ot_training_data.zarr"),
              couplings, per_stage_data, config, args.n_trajectories, train_idx,
              mask_heldout=True, labels=train_labels, split_flags=train_split)

    print("\n  -> eval zarr (ALL stages, held-out retained + tagged)", flush=True)
    save_zarr(os.path.join(args.output_dir, f"devo_{config['species_label']}_ot_eval_data.zarr"),
              couplings, per_stage_data, config, args.n_eval, all_idx,
              mask_heldout=False, labels=all_labels, split_flags=all_split)

    print(f"\nDone {args.species} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
