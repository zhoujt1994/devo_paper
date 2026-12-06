"""Iterative ("rollout") inference of a Devo model along a stage chain (step 1 of methods/2_05_embryo_benchmark_inference.md).

The script starts from 2,500 real cells of the first stage and generates every later stage of the chain; the source of
each step is the model's own output of the step before (run_inference.py: the source of every pair is real cells).

  --start_stage / --end_stage   ends of the chain (mouse E3.5 to E13.5, 18 steps; zebrafish hpf3.3 to hpf24, 14 steps)
  --stages                      explicit chain, may skip stages (used for Tasks 3 and 4: E12.5,E13.5)
  --seed_cell_types, --n_cells, --seed_tag, --save_seed_meta   seed cells balanced over cell types and a file with the
                                cell type and expression of every seed cell (used for Tasks 3 and 4)

Inputs:  the checkpoint (--model_path); the processed atlas of every stage of the chain under eval_paths.ATLAS; the
         conditioning tables named by the DEVO_* variables that the launcher exports.
Outputs: <out_dir>/pred_<model_name>_<stage>_<cond_mode>.npy for every generated stage (cells x 1,925 genes); the
         evaluation zarr store eval_paths.REF/test_zarrs_rollout/<...>.zarr, written once and reused by every model.
By convention --model_name ends in `_rollout`, so that the files do not collide with those of run_inference.py. The
scorer of Tasks 1 and 2 is given the model name with this suffix; its *_gensrc columns then measure the generated change
against the model's own output at the preceding stage.
"""
import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
import torch
import anndata
import scanpy as sc

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scoring"))
import eval_paths as P  # noqa: E402
from stages import STAGE_MAP, stage_map_for, SPECIES_STAGE_CHAIN  # noqa: E402

# The Devo package (PYTHONPATH=$DEVO_PKG).
from devo import utils, sample_utils  # noqa: E402
from devo.script_util import get_default_args  # noqa: E402
from devo.model import get_models  # noqa: E402
from devo.diffusion import create_diffusion  # noqa: E402
from devo.helper import dist_util  # noqa: E402


INDIR = str(P.ATLAS) + '/'
TEST_ZARR_DIR = str(P.REF / 'test_zarrs_rollout')
os.makedirs(TEST_ZARR_DIR, exist_ok=True)

N_CELLS = 2500

# Mouse stage chain in order (19 stages; E8.5b is not part of it).
MOUSE_STAGE_CHAIN = [
    'E3.5', 'E4.5', 'E5.25', 'E5.5', 'E6.25', 'E6.5', 'E6.75',
    'E7.0', 'E7.25', 'E7.5', 'E7.75', 'E8.0', 'E8.25', 'E8.5a',
    'E9.5', 'E10.5', 'E11.5', 'E12.5', 'E13.5',
]


# --- Data loading (as in run_inference.py) --------------------------------
HUMAN_H5AD = f'{INDIR}human_data/human_embryo_processed.h5ad'
_HUMAN_CACHE = {}



def _ct_column(adata, species):
    if species == 'human':
        for c in ('final_annotation', 'annotation'):
            if c in adata.obs.columns:
                return c
        raise KeyError("human h5ad lacks final_annotation/annotation")
    return 'cell_type'


def load_processed_stage(stage, species='mouse'):
    """Load a processed h5ad for a stage of the requested species; unifies the
    cell-type column to obs['cell_type'] (human uses final_annotation)."""
    if species == 'mouse':
        path = f'{INDIR}mouse_data/seurat_object_{stage}_processed.h5ad'
        return anndata.read_h5ad(path, 'r').to_memory()
    if species == 'zebrafish':
        path = f'{INDIR}zebrafish_data/seurat_object_{stage}_processed.h5ad'
        return anndata.read_h5ad(path, 'r').to_memory()
    if species == 'human':
        full = _HUMAN_CACHE.get('adata')
        if full is None:
            full = anndata.read_h5ad(HUMAN_H5AD, 'r').to_memory()
            _HUMAN_CACHE['adata'] = full
        sub = full[full.obs['stage'].astype(str) == stage].copy()
        ctcol = _ct_column(sub, species)
        if ctcol != 'cell_type':
            sub.obs['cell_type'] = sub.obs[ctcol]
        return sub
    raise ValueError(f"unknown species: {species}")


def build_rollout_test_zarr(stages, cond_mode, species='mouse',
                            n_cells=None, seed_cts=None, seed_tag=''):
    """Build a T = len(stages) zarr.

    Frame 0 has REAL expression from stages[0]; that's where the rollout starts.
    Frames 1..T-1 just need correct metadata (stage label etc.). Their `.X`
    content is ignored at inference time because `sample_sequence` overwrites
    each position with the model's own previous output.

    Optional (off by default):
      n_cells   override N_CELLS (rollout rows = independent trajectories).
      seed_cts  list of cell types; frame-0 cells are restricted to an EQUAL-SIZED
                subsample per cell type, so the rollout seeds are balanced across
                them instead of following the stage's real cell-type proportions
                (rare cell types otherwise get a handful of rows). Only frame 0 is
                touched; later frames' expression is overwritten by the model
                anyway, and their metadata is per-frame stage labels.
      seed_tag  suffix so a balanced zarr never collides with the standard one.
    """
    n_cells = N_CELLS if n_cells is None else n_cells
    smap = stage_map_for(species)
    _pfx = '' if species == 'mouse' else f'{species}_'
    zarr_name = f'{_pfx}rollout_{stages[0]}_to_{stages[-1]}_{cond_mode}{seed_tag}'
    zarr_path = f'{TEST_ZARR_DIR}/{zarr_name}.zarr'

    # Required arrays so a partial-write is detectable.
    required = ('video', 'species', 'stage', 'drug', 'growth_factor',
                'disease', 'real_cell_type', 'video_name', 'neigh_graph')
    def _complete():
        import zarr as _zarr
        try:
            z = _zarr.open(zarr_path, mode='r')
            return all(k in z for k in required)
        except Exception:
            return False

    # Fast path: complete zarr exists, no lock needed.
    if os.path.exists(zarr_path) and _complete():
        return zarr_name

    # Double-checked locking against concurrent SLURM tasks.
    from filelock import FileLock
    lock_path = f'{zarr_path}.lock'
    os.makedirs(TEST_ZARR_DIR, exist_ok=True)
    with FileLock(lock_path):
        # Another process may have finished while we waited.
        if os.path.exists(zarr_path) and _complete():
            return zarr_name
        # Wipe any partial write.
        if os.path.exists(zarr_path):
            import shutil
            shutil.rmtree(zarr_path)

        adata_list = []
        for si, s in enumerate(stages):
            a = load_processed_stage(s, species)
            a.obs['stage'] = smap[s]
            if si == 0 and seed_cts:
                ct = a.obs['cell_type'].astype(str).values
                per = max(1, int(np.ceil(n_cells / len(seed_cts))))
                rng = np.random.default_rng(0)
                keep = []
                for c in seed_cts:
                    pos = np.flatnonzero(ct == c)
                    if pos.size == 0:
                        raise SystemExit(f'seed cell type absent at {s}: {c}')
                    keep.append(rng.choice(pos, size=min(per, pos.size), replace=False))
                    print(f'  seed pool {c}: {len(keep[-1])} of {pos.size} cells', flush=True)
                a = a[np.sort(np.concatenate(keep))].copy()
            adata_list.append(a)
        combined = sc.concat(adata_list)
        combined.obs['disease']     = 'healthy'
        combined.obs['drug']        = 'none'
        combined.obs['species']     = species
        combined.obs['neigh_graph'] = 'none'
        combined.obs['real_cell_type'] = combined.obs['cell_type'].astype(str).str.lower()

        if cond_mode == 'unknown':
            combined.obs['growth_factor'] = 'unknown'
        elif cond_mode == 'known':
            combined.obs['growth_factor'] = combined.obs['real_cell_type']
        elif cond_mode == 'srcct':
            # Rollout has no single fixed source CT across the chain. Set to
            # real_cell_type per frame for parity with the other path.
            combined.obs['growth_factor'] = combined.obs['real_cell_type']
        else:
            raise ValueError(f'unknown cond_mode: {cond_mode}')

        combined.obs_names = pd.RangeIndex(combined.shape[0])
        random.seed(42)
        utils.create_test_zarr(
            data_=combined, output_dir=f'{TEST_ZARR_DIR}/', output_name=zarr_name,
            unique_stages=[smap[s] for s in stages], batch_size=n_cells,
        )
    return zarr_name


def run_rollout(model, diffusion, zarr_name, llm_model):
    test_data = utils.get_test_data(
        output_dir=TEST_ZARR_DIR + '/', output_name=zarr_name + '.zarr',
        disease=False, llm_model=llm_model,
    )
    videos, frames, stages, species, gfs, diseases, drugs, stage_us = test_data[:8]

    generated = sample_utils.sample_sequence(
        model=model,
        # start = frame 0 (real cells, encoded conditioning)
        start_scvideo=videos[:, 0, :],
        start_stage=stages[:, 0, :],
        start_stage_u=stage_us[:, 0, :],
        start_frame=frames[:, 0],
        start_species=species[:, 0, :],
        start_growthfactor=gfs[:, 0, :],
        start_disease=diseases[:, 0, :],
        start_drug=drugs[:, 0, :],
        # to_generate = frames 1..T-1 (their conditioning; expr ignored)
        to_generate_frame=frames[:, 1:],
        to_generate_stage=stages[:, 1:, :],
        to_generate_stage_u=stage_us[:, 1:, :],
        to_generate_species=species[:, 1:, :],
        to_generate_growthfactor=gfs[:, 1:, :],
        to_generate_disease=diseases[:, 1:, :],
        to_generate_drug=drugs[:, 1:, :],
        diffusion=diffusion, num_steps=1000, use_ddim=True,
    )
    return generated.detach().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', required=True,
                        help='Saved filenames: pred_<name>_<stage>_<cond_mode>.npy. '
                             'Convention: include "_rollout" so they don\'t collide '
                             'with independent-inference predictions.')
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--llama', type=str, default='false')
    parser.add_argument('--source_cond_mode', type=str, default='isolated',
                        choices=['legacy', 'isolated', 'film', 'adaln'])
    parser.add_argument('--residual_target', type=str, default='false')
    parser.add_argument('--flow_matching', type=str, default='false',
                        help='Must match training. Flow-matching diffusion object and Euler ODE sampler.')
    parser.add_argument('--delta_u_cond', type=str, default='false')
    parser.add_argument('--species', type=str, default='mouse',
                        choices=['mouse', 'zebrafish', 'human'],
                        help='Atlas, stage map and stage chain (mouse 19 stages, zebrafish 15, human 3).')
    parser.add_argument('--start_stage', type=str, default='E3.5')
    parser.add_argument('--end_stage', type=str, default='E13.5')
    parser.add_argument('--cond_mode', type=str, default='unknown',
                        choices=['unknown', 'known', 'srcct'])
    parser.add_argument('--out_dir', type=str, required=True,
                        help='Folder of the prediction files, eval_paths.PRED/<run_name>/ in the pipeline.')
    parser.add_argument('--n_cells', type=int, default=None,
                        help=f'rollout trajectories (default {N_CELLS})')
    parser.add_argument('--seed_cell_types', type=str, default='',
                        help='comma-separated cell types; frame-0 seeds are balanced '
                             'equally across them instead of following the real '
                             'cell-type proportions of the start stage')
    parser.add_argument('--seed_tag', type=str, default='',
                        help='suffix for the cached zarr when seeds are customised')
    parser.add_argument('--stages', type=str, default='',
                        help='explicit comma-separated stage chain, overriding '
                             '--start_stage/--end_stage. Lets the chain SKIP stages '
                             '(e.g. a held-out-only chain E7.75,E8.25,E8.5a); the model '
                             'conditions on delta-u so non-adjacent steps are fine.')
    parser.add_argument('--save_seed_meta', type=str, default='false',
                        help='also write <out_dir>/seed_<model_name>_<cond>.npz with the '
                             'frame-0 cell type and expression per rollout row, so '
                             'generated cells can be grouped by the cell type they '
                             'descended from')
    args = parser.parse_args()

    use_llama = args.llama.lower() == 'true'
    use_residual = args.residual_target.lower() == 'true'
    use_delta_u = args.delta_u_cond.lower() == 'true'
    llm_model = 'Bio-Medical-Llama-3-8B' if use_llama else 'GPT'

    chain = SPECIES_STAGE_CHAIN[args.species]
    if args.stages.strip():
        stages = [s for s in args.stages.split(',') if s.strip()]
        bad = [s for s in stages if s not in chain]
        if bad:
            raise SystemExit(f'stage(s) not in the {args.species} chain: {bad}')
        if len(stages) < 2:
            raise SystemExit('--stages needs at least a source and a target')
        if [chain.index(s) for s in stages] != sorted(chain.index(s) for s in stages):
            raise SystemExit('--stages must be in developmental order')
        _explicit_stages = stages
    else:
        _explicit_stages = None
    # For non-mouse species the start/end defaults (mouse E3.5/E13.5) are not
    # in the chain; fall back to the full species chain unless the user passed
    # explicit, valid start/end stages.
    if args.species != 'mouse' and (args.start_stage not in chain
                                    or args.end_stage not in chain):
        start_stage, end_stage = chain[0], chain[-1]
    else:
        start_stage, end_stage = args.start_stage, args.end_stage
    if _explicit_stages is not None:
        stages = _explicit_stages
    else:
        try:
            si = chain.index(start_stage)
            ei = chain.index(end_stage)
        except ValueError:
            raise SystemExit(f'start/end stage not in chain; valid: {chain}')
        if si >= ei:
            raise SystemExit('end_stage must be after start_stage')
        stages = chain[si:ei + 1]

    print(f"=== Rollout inference: {args.model_name} ===", flush=True)
    print(f"  species={args.species}  start={stages[0]}  end={stages[-1]}  "
          f"steps={len(stages) - 1}", flush=True)
    print(f"  cond_mode={args.cond_mode}", flush=True)

    seed_cts = [c for c in args.seed_cell_types.split(',') if c.strip()]
    seed_tag = args.seed_tag or ('_balseed' if seed_cts else '')
    zarr_name = build_rollout_test_zarr(stages, args.cond_mode, args.species,
                                        n_cells=args.n_cells, seed_cts=seed_cts,
                                        seed_tag=seed_tag)

    model_args = get_default_args()
    model_args.update({
        'gene_size': 1925, 'hidden_sizes': 2048, 'num_heads': 8, 'num_layers': 3,
        'tahoe': False, 'llama': use_llama, 'llm_model': llm_model,
        'source_cond_mode': args.source_cond_mode,
    })
    if use_delta_u:
        model_args['delta_u_cond'] = True

    model = get_models(model_args).to(dist_util.dev())
    _diff_kwargs = dict(timestep_respacing='')
    if args.flow_matching.lower() == 'true':
        _diff_kwargs['flow_matching'] = True
    if use_residual:
        _diff_kwargs['residual_target'] = True
    diffusion = create_diffusion(**_diff_kwargs)
    state_dict = dist_util.load_state_dict(args.model_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    sample_utils.attach_zinb_head(model, state_dict)   # does nothing unless the checkpoint has a ZINB head
    if unexpected:
        print(f"  [load_state_dict] ignored {len(unexpected)} training-only keys", flush=True)
    model.to(dist_util.dev())
    model.eval()

    gen = run_rollout(model, diffusion, zarr_name, llm_model)
    # gen: [N_CELLS, T-1, D]   T-1 generated stages = stages[1:]

    os.makedirs(args.out_dir, exist_ok=True)

    if args.save_seed_meta.lower() == 'true':
        # row i of every generated frame descends from the frame-0 cell of row i,
        # so real_cell_type[:, 0] is that row's "told" cell type.
        import zarr as _zarr
        _z = _zarr.open(f'{TEST_ZARR_DIR}/{zarr_name}.zarr', mode='r')
        seed_ct = np.asarray(_z['real_cell_type'][:, 0]).astype(str)
        seed_x = np.asarray(_z['video'][:, 0, :], dtype=np.float32)
        sm = f'{args.out_dir}/seed_{args.model_name}_{args.cond_mode}.npz'
        np.savez_compressed(sm, seed_cell_type=seed_ct, seed_expr=seed_x,
                            start_stage=stages[0], stages=np.array(stages))
        print(f'  saved {sm}  ({len(seed_ct)} rows, '
              f'{len(set(seed_ct))} distinct seed cell types)', flush=True)

    for t_idx, stage in enumerate(stages[1:]):
        frame = gen[:, t_idx, :]
        out = f'{args.out_dir}/pred_{args.model_name}_{stage}_{args.cond_mode}.npy'
        np.save(out, frame.astype(np.float32))
        print(f"  saved {out}  shape={frame.shape}", flush=True)
    print("done.", flush=True)


if __name__ == '__main__':
    main()
