"""One-step inference of a Devo model on held-out stage pairs (step 1 of methods/2_05_embryo_benchmark_inference.md).

For every (target, source) stage pair the script builds, or reuses, an evaluation zarr store with 2,500 real cells of the
source stage and the labels of the target stage, loads one checkpoint, and generates one cell of the target stage from each
source cell. The source cells are real cells (compare run_inference_rollout.py, where the source is the model's own output).

  --cond_mode unknown   the cell-type conditioning slot (growth_factor) is 'unknown' (the mode of every benchmark run);
              known / srcct write the target or the source cell type into the slot
  --stage_set heldout   the held-out mouse pairs of stages.py; --pair TARGET:SOURCE runs one pair (used for zebrafish)
  --source_cond_mode, --flow_matching, --delta_u_cond, --residual_target   must be those of the training run

Inputs:  the checkpoint (--model_path); the processed atlas of the two stages under eval_paths.ATLAS; the conditioning tables
         named by DEVO_STAGE_U_PATH and DEVO_STAGE_EMBED_PATH and the other DEVO_* variables that the launcher exports.
Outputs: <out_dir>/pred_<model_name>_<target>_<cond_mode>.npy (2,500 cells x 1,925 genes, log1p of counts per 10,000);
         eval_paths.TEST_ZARRS/<source>_<target>_<cond_mode>.zarr (zebrafish: prefix `zebrafish_`), written once and reused by
         every model.
An existing prediction file is not written again.

    python run_inference.py --model_name v2u_hoct_symdrop_latae200r5_s42 --model_path <ckpt> --out_dir <dir> \
        --llama false --flow_matching true --source_cond_mode isolated --residual_target false --delta_u_cond true \
        --stage_set heldout --cond_mode unknown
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
from stages import STAGE_MAP, get_pairs, stage_map_for  # noqa: E402
from model_space import to_model_space  # noqa: E402

# The Devo package (PYTHONPATH=$DEVO_PKG).
from devo import utils, sample_utils  # noqa: E402
from devo.script_util import get_default_args  # noqa: E402
from devo.model import get_models  # noqa: E402
from devo.diffusion import create_diffusion  # noqa: E402
from devo.helper import dist_util  # noqa: E402


INDIR = str(P.ATLAS) + '/'
# Evaluation zarr stores (one per stage pair, reused by every model).
TEST_ZARR_DIR = str(P.TEST_ZARRS)
os.makedirs(TEST_ZARR_DIR, exist_ok=True)

N_CELLS = 2500


# --- Data loading ----------------------------------------------------------
# Human is one combined h5ad subset by obs['stage']; cell-type lives in
# obs['final_annotation'] (fallback obs['annotation']). Mouse/zebrafish are
# per-stage files with obs['cell_type']. The 1925-gene panel is shared.
HUMAN_H5AD = f'{INDIR}human_data/human_embryo_processed.h5ad'
_HUMAN_CACHE = {}  # lazily loaded full human adata (in-memory)



def _ct_column(adata, species):
    """Name of the obs column holding cell-type labels for this species."""
    if species == 'human':
        for c in ('final_annotation', 'annotation'):
            if c in adata.obs.columns:
                return c
        raise KeyError("human h5ad lacks final_annotation/annotation")
    return 'cell_type'


def load_processed_stage(stage, species='mouse'):
    """Load a processed h5ad for a given stage of the requested species.

    Returns an AnnData whose obs has a unified 'cell_type' column (copied from
    the species-specific cell-type column when needed) so downstream code is
    species-agnostic.
    """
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


def _zarr_is_complete(zarr_path):
    """Verify a test zarr has all required keys (guards against partial writes
    from a concurrent process that was mid-creation)."""
    import zarr as _zarr
    required = ('video', 'species', 'stage', 'drug', 'growth_factor',
                'disease', 'real_cell_type', 'video_name', 'neigh_graph')
    try:
        z = _zarr.open(zarr_path, mode='r')
        return all(k in z for k in required)
    except Exception:
        return False


def create_test_zarr(cond_stage, target_stage, cond_mode, species='mouse'):
    """Build (or reuse) a 2-frame test zarr for the (cond, target, mode) combo.

    cond_mode:
      unknown -> growth_factor = 'unknown'
      known   -> growth_factor = target cell_type (oracle)
      srcct   -> growth_factor = source cell_type (source CT conditioning)

    species selects the data source + STAGE_MAP + the 'species' literal written
    into the zarr (must be 'mouse'/'zebrafish'/'human'). The model's stage
    embedding key is f"{species}_{stage_label}".
    """
    smap = stage_map_for(species)
    # Mouse stores have no prefix; the other species carry a species prefix.
    _pfx = '' if species == 'mouse' else f'{species}_'
    zarr_name = f'{_pfx}{cond_stage}_{target_stage}_{cond_mode}'
    zarr_path = f'{TEST_ZARR_DIR}/{zarr_name}.zarr'
    # Use a lockfile to serialize concurrent writers across SLURM jobs.
    lock_path = f'{zarr_path}.lock'
    # Fast path: complete zarr, no need to enter the critical section.
    if os.path.exists(zarr_path) and _zarr_is_complete(zarr_path):
        return zarr_name
    from filelock import FileLock
    with FileLock(lock_path):
        # Re-check under lock: another process may have finished while we waited.
        if os.path.exists(zarr_path) and _zarr_is_complete(zarr_path):
            return zarr_name
        # If a partial write exists, nuke it.
        if os.path.exists(zarr_path) and not _zarr_is_complete(zarr_path):
            import shutil as _sh
            print(f'  removing incomplete zarr: {zarr_path}', flush=True)
            _sh.rmtree(zarr_path, ignore_errors=True)

    print(f"  building test zarr: {zarr_name}", flush=True)
    adata_cond = load_processed_stage(cond_stage, species)
    adata_target = load_processed_stage(target_stage, species)
    cond_zarr = smap[cond_stage]
    target_zarr = smap[target_stage]
    adata_cond.obs['stage'] = cond_zarr
    adata_target.obs['stage'] = target_zarr

    combined = sc.concat([adata_cond, adata_target])
    combined.obs['disease']     = 'healthy'
    combined.obs['drug']        = 'none'
    combined.obs['species']     = species
    combined.obs['neigh_graph'] = 'none'
    combined.obs['real_cell_type'] = combined.obs['cell_type'].astype(str).str.lower()

    if cond_mode == 'unknown':
        combined.obs['growth_factor'] = 'unknown'
    elif cond_mode == 'known':
        # target CT leaked into the conditioning slot (oracle)
        combined.obs['growth_factor'] = combined.obs['cell_type'].astype(str).str.lower()
    elif cond_mode == 'srcct':
        # source CT: each pair of frames shares the SOURCE cell type via the slot.
        # Since anndatas are concatenated in order [cond..., target...], the source
        # CT block corresponds to the first len(adata_cond) rows. For the target
        # rows, set growth_factor = corresponding source cell's CT. With 2500 cells
        # per stage, we pair row-by-row in the same order.
        n_cond = adata_cond.shape[0]
        src_ct = adata_cond.obs['cell_type'].astype(str).str.lower().values
        gf = np.empty(combined.shape[0], dtype=object)
        gf[:n_cond] = src_ct
        # target rows get matched 1:1 with source rows (same ordering as utils.create_test_zarr)
        gf[n_cond:n_cond + len(src_ct)] = src_ct[: combined.shape[0] - n_cond]
        combined.obs['growth_factor'] = gf
    else:
        raise ValueError(f"unknown cond_mode: {cond_mode}")

    random.seed(42)
    combined.obs_names = pd.RangeIndex(combined.shape[0])
    utils.create_test_zarr(
        data_=combined, output_dir=f'{TEST_ZARR_DIR}/', output_name=zarr_name,
        unique_stages=[cond_zarr, target_zarr], batch_size=N_CELLS,
    )
    return zarr_name


def run_one_pair(model, diffusion, zarr_name, llm_model, zscore_stats=None):
    """One-step prediction for the cells of one evaluation zarr store. Also called by pipeline/organoid_disease/inference/
    (organoid_infer.py, organoid_infer_multi.py), which set TEST_ZARR_DIR to their own folder and pass zscore_stats=None.
    zscore_stats (dict with `mean` and `std`) standardises the source and maps the prediction back; no model of the paper
    uses it."""
    test_data = utils.get_test_data(
        output_dir=TEST_ZARR_DIR + '/', output_name=zarr_name + '.zarr',
        disease=False, llm_model=llm_model,
    )
    videos, frames, stages, species, gfs, diseases, drugs, stage_us = test_data[:8]
    # Source cells in the space of the model, log1p of counts per 10,000. The evaluation zarr stores of the embryo are
    # already in this space, so the call returns its input (see model_space.py).
    videos = to_model_space(videos, where="run_inference:videos")
    if zscore_stats is not None:
        mean_t = torch.from_numpy(zscore_stats['mean']).to(videos.device)
        std_t = torch.from_numpy(zscore_stats['std']).to(videos.device)
        videos = torch.clamp((videos - mean_t) / std_t, -10.0, 10.0)
    generated = sample_utils.sample_sequence(
        model=model, start_scvideo=videos[:, 0, :],
        start_stage=stages[:, 0, :], start_stage_u=stage_us[:, 0, :],
        start_frame=frames[:, 0], start_species=species[:, 0, :],
        start_growthfactor=gfs[:, 0, :], start_disease=diseases[:, 0, :],
        start_drug=drugs[:, 0, :],
        to_generate_frame=frames[:, 1:2], to_generate_stage=stages[:, 1:2, :],
        to_generate_stage_u=stage_us[:, 1:2, :], to_generate_species=species[:, 1:2, :],
        to_generate_disease=diseases[:, 1:2, :], to_generate_growthfactor=gfs[:, 1:2, :],
        to_generate_drug=drugs[:, 1:2, :],
        diffusion=diffusion, num_steps=1000, use_ddim=True,
    )
    pred = generated[:, 0, :].detach().cpu().numpy()
    if zscore_stats is not None:
        pred = pred * zscore_stats['std'] + zscore_stats['mean']
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--llama', type=str, default='false')
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--source_cond_mode', type=str, default='legacy',
                        choices=['legacy', 'isolated', 'film', 'adaln'])
    parser.add_argument('--residual_target', type=str, default='false')
    parser.add_argument('--flow_matching', type=str, default='false',
                        help='Must match training. Builds the flow-matching diffusion object and '
                             'the Euler ODE sampler.')
    parser.add_argument('--residual_scale', type=float, default=1.0,
                        help='Must match training. 1.33 for random pairs, 1.17 for adjacent.')
    parser.add_argument('--delta_u_cond', type=str, default='false',
                        help='Must match training. Adds the DeltaUEmbedder to the model.')
    parser.add_argument('--residual_input_split', type=str, default='auto',
                        help='auto = enabled when residual_target=true (matches train default).')
    parser.add_argument('--species', type=str, default='mouse',
                        choices=['mouse', 'zebrafish', 'human'],
                        help='Atlas, stage map and the species label written into the zarr store.')
    parser.add_argument('--stage_set', type=str, default='seen',
                        choices=['seen', 'heldout', 'all'])
    parser.add_argument('--pair', type=str, default='',
                        help='If set ("TARGET:SOURCE"), run only this pair and '
                             'ignore --stage_set. Used by per-pair array launchers.')
    parser.add_argument('--cond_mode', type=str, default='unknown',
                        choices=['unknown', 'known', 'srcct'])
    parser.add_argument('--out_dir', type=str, required=True,
                        help='Folder of the prediction files, eval_paths.PRED/<run_name>/ in the pipeline.')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    use_llama = args.llama.lower() == 'true'
    use_residual = args.residual_target.lower() == 'true'
    use_delta_u = args.delta_u_cond.lower() == 'true'
    if args.residual_input_split == 'auto':
        use_input_split = use_residual
    else:
        use_input_split = args.residual_input_split.lower() == 'true'
    llm_model = 'Bio-Medical-Llama-3-8B' if use_llama else 'GPT'

    print(f"=== Inference: {args.model_name} ===", flush=True)
    print(f"  path: {args.model_path}", flush=True)
    print(f"  arch: llama={use_llama} num_heads={args.num_heads} "
          f"source_cond_mode={args.source_cond_mode} residual_target={use_residual}", flush=True)
    print(f"  eval: stage_set={args.stage_set} cond_mode={args.cond_mode}", flush=True)

    model_args = get_default_args()
    model_args.update({
        'gene_size': 1925, 'hidden_sizes': 2048,
        'num_heads': args.num_heads, 'num_layers': 3,
        'tahoe': False, 'llama': use_llama, 'llm_model': llm_model,
        'source_cond_mode': args.source_cond_mode,
    })
    # These flags are passed only when they differ from the default.
    if use_delta_u:
        model_args['delta_u_cond'] = use_delta_u
    if use_input_split:
        model_args['residual_input_split'] = use_input_split
    model = get_models(model_args).to(dist_util.dev())
    use_flow_matching = args.flow_matching.lower() == 'true'
    _diff_kwargs = dict(timestep_respacing='')
    if use_flow_matching:
        _diff_kwargs['flow_matching'] = True
    if use_residual:
        _diff_kwargs['residual_target'] = True
    if args.residual_scale != 1.0:
        _diff_kwargs['residual_scale'] = args.residual_scale
    diffusion = create_diffusion(**_diff_kwargs)
    # strict=False: parameters that only the training loss uses are ignored at inference.
    state_dict = dist_util.load_state_dict(args.model_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    sample_utils.attach_zinb_head(model, state_dict)   # does nothing unless the checkpoint has a ZINB head
    if unexpected:
        print(f"  [load_state_dict] ignored {len(unexpected)} training-only "
              f"keys: {[k for k in unexpected if 'sigma_bio' in k][:3]}{'...' if len(unexpected) > 3 else ''}",
              flush=True)
    if missing:
        print(f"  [load_state_dict] WARN missing {len(missing)} keys: {missing[:5]}", flush=True)
    model.to(dist_util.dev())
    model.eval()

    if args.pair:
        t, s = [p.strip() for p in args.pair.split(':')]
        pairs = [(t, s)]
        print(f"  --pair override: {t} <- {s}", flush=True)
    else:
        pairs = get_pairs(args.stage_set, args.species)
        print(f"  {len(pairs)} pairs (species={args.species})", flush=True)

    for target_stage, cond_stage in pairs:
        out_path = f'{args.out_dir}/pred_{args.model_name}_{target_stage}_{args.cond_mode}.npy'
        if os.path.exists(out_path):
            print(f"  {target_stage}: cached, skipping", flush=True)
            continue
        print(f"  {target_stage} <- {cond_stage} [{args.cond_mode}]...", flush=True)
        zarr_name = create_test_zarr(cond_stage, target_stage, args.cond_mode,
                                     args.species)
        with torch.no_grad():
            pred = run_one_pair(model, diffusion, zarr_name, llm_model)
        np.save(out_path, pred)
        print(f"    saved: {out_path}  shape={pred.shape}", flush=True)

    print(f"Done: {args.model_name}", flush=True)


if __name__ == '__main__':
    main()
