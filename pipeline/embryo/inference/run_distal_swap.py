"""Task 7 steering inference of one Devo model from one source population (step 3 of methods/2_17_steering.md).

Source cells of one progenitor cell type are taken from a source zarr store, reduced to N_SUB = 250 cells (fixed draw,
numpy RandomState(0)), given the target stage E8.5a, and generated once per forced fate: the cell type embedding of the
target is replaced by the embedding of the fate, with identical source cells and identical noise (torch seed 0 before every
fate). The fate `unknown` is generated in addition to the listed fates. The number of sampling steps of a flow-matching model
comes from DEVO_FM_STEPS (set by the launcher run_steer_infer.sh).

    python run_distal_swap.py <model> <checkpoint> <source zarr without .zarr> <source cell type> <source tag> <fate|fate|...>

<model> is the Task 7 name of scoring/t7/ladder_config.py (manifest name without the prefix `v2u_`). The launcher passes the
arguments of one line of `ladder_config.py <index>` and one line of `ladder_config.py --models`.

Inputs
  <checkpoint>                                        Devo checkpoint
  <source zarr>.zarr                                  evaluation zarr store with the source cells (eval_paths.TEST_ZARRS)
  table of the cell type labels                       the vector of the forced fate is read from the table that the model
                                                      was trained with: the file named by DEVO_GF_EMBED_PATH when that
                                                      variable is set (arm `gf1h`: one-hot table), otherwise
                                                      eval_paths.EMBED/GPT_embeddings_growth_factor.tsv (text embeddings).
                                                      This is the rule by which the Devo package chooses the table for the
                                                      labels of the source zarr store.
  conditioning tables named by DEVO_STAGE_U_PATH, DEVO_STAGE_EMBED_PATH (launcher)
Outputs
  eval_paths.PRED/<run_name>/steer/pred_<model>_<source tag>_<fate>.npy   250 x 1,925 generated cells, one file per fate
  (a temporary zarr store distalL_<model>_<source tag>_src.zarr in eval_paths.TEST_ZARRS is written and removed)
"""
import os, sys, shutil
import numpy as np, zarr, torch

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scoring"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scoring" / "t7"))
import eval_paths as P                                   # noqa: E402
import ladder_config as LC                               # noqa: E402

# The launcher sets DEVO_STAGE_U_PATH (table of all stages); this default applies only to a direct call without it.
os.environ.setdefault("DEVO_STAGE_U_PATH", f"{P.EMBED}/stage_U_label_v2.tsv")
os.environ.pop("DEVO_ZSCORE_STATS", None)
import run_inference as RI                               # noqa: E402
from devo import utils, sample_utils                     # noqa: E402

MODEL, CK, SRC_PATH, SRC_CT, DIST = sys.argv[1:6]
TARGETS = sys.argv[6].split("|") + ["unknown"]
SRC_ZARR = f"{SRC_PATH}.zarr"
TARGET_STAGE = "embryonic day 8.5a"
N_SUB = 250
OUT_DIR = LC.pred_dir(MODEL)                             # eval_paths.PRED/<run_name>/steer
os.makedirs(OUT_DIR, exist_ok=True)


def select_source_cells(src_zarr, src_ct, n_sub=None):
    """Source-cell selection of Task 7: the cells of cell type `src_ct`, reduced to n_sub by a fixed draw."""
    n_sub = N_SUB if n_sub is None else n_sub
    z0 = zarr.open(src_zarr, mode='r')
    rct = np.asarray(z0['real_cell_type'][:])
    idx = np.where([str(x).lower() == src_ct for x in rct[:, 0]])[0]
    rng = np.random.RandomState(0)
    if len(idx) > n_sub:
        idx = np.sort(rng.choice(idx, n_sub, replace=False))
    return z0, idx


def build_base():
    """Write a small source zarr store (the N_SUB selected cells; target stage E8.5a, target cell type label `unknown`),
    so that get_test_data embeds only these cells."""
    z0, idx = select_source_cells(SRC_ZARR, SRC_CT)
    base = f"{RI.TEST_ZARR_DIR}/distalL_{MODEL}_{DIST}_src.zarr"
    if os.path.exists(base):
        shutil.rmtree(base)
    g = zarr.open(base, mode='w', zarr_format=2)
    for k in z0.keys():
        a = np.asarray(z0[k][:])[idx]
        if k == 'stage':
            a[:, 1] = TARGET_STAGE
        if k == 'growth_factor':
            a[:, 1] = 'unknown'
        arr = g.create_array(k, shape=a.shape, dtype=a.dtype, chunks=(1,) + a.shape[1:])
        arr[:] = a
    print(f"[{DIST}] {SRC_CT}: -> {len(idx)}-cell source zarr -> E8.5a", flush=True)
    return base


def build_model():
    from devo.script_util import get_default_args
    from devo.model import get_models
    from devo.diffusion import create_diffusion
    from devo.helper import dist_util
    a = get_default_args()
    a.update({'gene_size': 1925, 'hidden_sizes': 2048, 'num_heads': 8, 'num_layers': 3,
              'tahoe': False, 'llama': False, 'llm_model': 'GPT',
              'source_cond_mode': os.environ.get('DEVO_SCM', 'isolated'),
              'delta_u_cond': True})
    model = get_models(a).to(dist_util.dev())
    # DEVO_FM and DEVO_SCM come from the manifest: the ablation contains a diffusion arm and an arm with the legacy source
    # conditioning, and a checkpoint loads without error (strict=False) into the wrong architecture.
    _fm = os.environ.get('DEVO_FM', 'true').lower() != 'false'
    diffusion = create_diffusion(timestep_respacing='', flow_matching=_fm)
    _sd = dist_util.load_state_dict(CK)
    model.load_state_dict(_sd, strict=False)
    # Checkpoints trained with the ZINB loss carry zinb_head.*; strict=False drops these weights, so the head is attached
    # again for DEVO_ZINB_EMIT (no effect on other checkpoints).
    from devo.sample_utils import attach_zinb_head as _azh; _azh(model, _sd)
    model.to(dist_util.dev()).eval()
    return model, diffusion


# Table of the forced fate vectors. It must be the table that the package uses for the cell type labels of the zarr store
# (devo/dataset.py reads DEVO_GF_EMBED_PATH with the same rule), otherwise a model trained with one-hot labels receives a
# text embedding that it never saw.
GF_TSV = os.environ.get("DEVO_GF_EMBED_PATH", "").strip() or f"{P.EMBED}/GPT_embeddings_growth_factor.tsv"


def main():
    import pandas as pd
    base = build_base()                             # small N_SUB-cell zarr in TEST_ZARR_DIR
    zname = os.path.basename(base)[:-5]             # strip '.zarr'
    model, diffusion = build_model()
    # Embed the (already-small) source ONCE; then only swap the gf embedding vector per fate.
    td = utils.get_test_data(output_dir=RI.TEST_ZARR_DIR + '/', output_name=zname + '.zarr',
                             disease=False, llm_model='GPT')
    videos, frames, stages, species, gfs, diseases, drugs, stage_us = td[:8]
    gf_tsv = pd.read_csv(GF_TSV, sep='\t', index_col=0)
    print(f"fate vectors from {os.path.basename(GF_TSV)}", flush=True)
    dev = videos.device

    def gfvec(f):
        return torch.tensor(gf_tsv.loc[f'mouse_growth_factor_{f}'].values,
                            dtype=gfs.dtype, device=dev)

    for f in TARGETS:
        slug = f.replace('/', '_').replace(' ', '')
        g = gfs.clone()
        g[:, 1, :] = gfvec(f)                       # FORCE target gf (identical source+noise)
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        with torch.no_grad():
            gen = sample_utils.sample_sequence(
                model=model, start_scvideo=videos[:, 0, :], start_stage=stages[:, 0, :],
                start_stage_u=stage_us[:, 0, :], start_frame=frames[:, 0], start_species=species[:, 0, :],
                start_growthfactor=g[:, 0, :], start_disease=diseases[:, 0, :], start_drug=drugs[:, 0, :],
                to_generate_frame=frames[:, 1:2], to_generate_stage=stages[:, 1:2, :],
                to_generate_stage_u=stage_us[:, 1:2, :], to_generate_species=species[:, 1:2, :],
                to_generate_disease=diseases[:, 1:2, :], to_generate_growthfactor=g[:, 1:2, :],
                to_generate_drug=drugs[:, 1:2, :], diffusion=diffusion, use_ddim=True)
        pred = gen[:, 0, :].detach().cpu().numpy()
        np.save(f"{OUT_DIR}/pred_{MODEL}_{DIST}_{slug}.npy", pred)
        print(f"saved pred_{MODEL}_{DIST}_{slug}.npy shape={pred.shape} (gf={f})", flush=True)
    shutil.rmtree(base)
    print(f"DISTAL_SWAP_DONE {MODEL} {DIST}")


if __name__ == "__main__":
    main()
