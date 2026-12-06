"""Model construction and one-step sampling for the flow-matching Devo models (helper module of
inference/eval_fm_morphogen.py, which imports build_fm_model and rollout).

Inputs:  a checkpoint; test data loaded with devo.utils.get_test_data.
Outputs: none when imported.

FIG3 eval: roll out an FM organoid model on an organ test zarr and score it.

Mirrors the original devo_reproducibility/05-2.test_data.ipynb::run_devo_test, but:
  * builds the FM model (source_cond_mode=isolated, delta_u_cond=True) +
    create_diffusion(flow_matching=True), loads strict=False;
  * autoregressive rollout from frame 0 with a CORRECTED stage_u update — the
    stock sample_utils.sample_sequence never advances start_stage_u, which pins
    the source developmental-time at day 0 for the whole rollout and breaks the
    Δu = u_target - u_source signal for delta_u models. Here the source stage_u
    advances with the rollout, matching how pairs were trained.

Outputs (into --out_dir, default ./results):
  {tag}_{organ}_adata.h5ad             X = predicted expr, obsm['true_data'] = real
  devo_{tag}_{organ}_metric.csv        columns [time, cell_type, pearsonr]
where tag = 'fine_tune' or 'zero_shot'. The metric is the per (stage x growth-
factor) pseudobulk (mean over cells) Pearson across genes — identical to the
original so the Fig3 notebooks consume it unchanged.

Run with PYTHONPATH=$DEVO_PKG and CWD=repro2 (the
loader reads ../datasets/*_embeddings_*.tsv + stage_U_label.tsv relatively).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch
import anndata as ad
from scipy.stats import pearsonr

from devo.script_util import get_default_args
from devo.model import get_models
from devo.diffusion import create_diffusion
from devo.helper import dist_util
from devo import utils
from devo.sample_utils import sample_next_frame


def build_fm_model(model_path, gene_size=1925):
    """FM model + diffusion matching the grid base recipe (isolated + delta_u,
    flow-matching, lognorm). strict=False tolerates training-only keys.

    gene_size must match the panel the checkpoint was trained on: 1925 for every
    model built on datasets/filtered_genes.npy, 2000 for the morphogen models
    built on datasets/morphogen_panel2000.npy."""
    a = get_default_args()
    a.update({
        'gene_size': gene_size, 'hidden_sizes': 2048, 'num_heads': 8, 'num_layers': 3,
        'tahoe': False, 'llama': False, 'llm_model': 'GPT',
        'source_cond_mode': 'isolated', 'delta_u_cond': True,
    })
    model = get_models(a).to(dist_util.dev())
    diffusion = create_diffusion(timestep_respacing='', flow_matching=True)
    state = dist_util.load_state_dict(model_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"  [load] ignored {len(unexpected)} training-only keys "
              f"(e.g. {[k for k in unexpected][:3]})", flush=True)
    if missing:
        print(f"  [load] WARN missing {len(missing)} keys: {missing[:5]}", flush=True)
    model.to(dist_util.dev())
    model.eval()
    return model, diffusion


@torch.no_grad()
def rollout(model, diffusion, td, num_steps=1000):
    """Autoregressive rollout from frame 0 to all later frames. Source of step
    t+1 is the model's own prediction at step t; stage_u advances too."""
    (videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs,
     stage_us, drugs, gfs, diseases, speciess, stages, frame_s, real_cts) = td

    T = videos.shape[1]
    src_x   = videos[:, 0, :]
    src_st  = stage_embs[:, 0, :]
    src_u   = stage_us[:, 0, :]
    src_fr  = frames[:, 0]
    src_sp  = species_embs[:, 0, :]
    src_gf  = gf_embs[:, 0, :]
    src_dis = disease_embs[:, 0, :]
    src_dr  = drug_embs[:, 0, :]

    gen = []
    for t in range(1, T):
        cond = {
            'frame':        torch.cat([src_fr, frames[:, t]]),
            'stage':        torch.cat([src_st,  stage_embs[:, t, :]],  dim=-1),
            'stage_u':      torch.cat([src_u,   stage_us[:, t, :]],    dim=-1),
            'species':      torch.cat([src_sp,  species_embs[:, t, :]], dim=-1),
            'growthfactor': torch.cat([src_gf,  gf_embs[:, t, :]],     dim=-1),
            'disease':      torch.cat([src_dis, disease_embs[:, t, :]], dim=-1),
            'drug':         torch.cat([src_dr,  drug_embs[:, t, :]],   dim=-1),
        }
        pred = sample_next_frame(model=model, prev_frame=src_x, condition=cond,
                                 diffusion=diffusion, num_steps=num_steps, use_ddim=True)
        gen.append(pred.unsqueeze(1))
        # advance the source to this prediction / this stage's conditioning
        src_x, src_fr = pred, frames[:, t]
        src_st, src_u = stage_embs[:, t, :], stage_us[:, t, :]
        src_sp, src_gf = species_embs[:, t, :], gf_embs[:, t, :]
        src_dis, src_dr = disease_embs[:, t, :], drug_embs[:, t, :]
        print(f"  rollout frame {t}/{T-1}", flush=True)
    return torch.cat(gen, dim=1)  # [B, T-1, D]


def run(model_path, test_dir, test_file, organ, tag, out_dir, num_steps):
    print(f"=== eval {tag} / {organ} : {model_path} ===", flush=True)
    model, diffusion = build_fm_model(model_path)
    td = utils.get_test_data(output_dir=test_dir, output_name=test_file,
                             disease=False, llm_model='GPT')
    videos = td[0]
    stages_lbl = td[12]   # [B, T] str
    gfs_lbl    = td[9]    # [B, T] str
    frames_lbl = td[13]

    generated = rollout(model, diffusion, td, num_steps=num_steps)  # [B, T-1, D]
    pred  = generated.detach().cpu().numpy()
    true  = videos[:, 1:, :].detach().cpu().numpy()
    B, Tm1, D = pred.shape

    pred_flat = pred.reshape(B * Tm1, D)
    true_flat = true.reshape(B * Tm1, D)
    obs = pd.DataFrame({
        'stages': np.asarray(stages_lbl[:, 1:]).reshape(-1).astype(str),
        'gfs':    np.asarray(gfs_lbl[:, 1:]).reshape(-1).astype(str),
        'frames': np.asarray(frames_lbl[:, 1:]).reshape(-1).astype(str),
    })
    adata = ad.AnnData(X=pred_flat, obs=obs)
    adata.obsm['true_data'] = true_flat

    os.makedirs(out_dir, exist_ok=True)
    adata_path = os.path.join(out_dir, f"{tag}_{organ}_adata.h5ad")
    adata.write(adata_path)
    print(f"  wrote {adata_path}  ({adata.shape})", flush=True)

    rows = []
    for st in adata.obs.stages.unique():
        for gf in adata.obs.gfs.unique():
            m = (adata.obs.stages == st) & (adata.obs.gfs == gf)
            n = int(m.sum())
            if n == 0:
                continue
            gen_pb  = adata.X[m.values].mean(axis=0)
            true_pb = adata.obsm['true_data'][m.values].mean(axis=0)
            if np.std(gen_pb) == 0 or np.std(true_pb) == 0:
                continue
            r, _ = pearsonr(gen_pb, true_pb)
            rows.append([st, gf, r, n])
    df = pd.DataFrame(rows, columns=['time', 'cell_type', 'pearsonr', 'n_cells'])
    csv_path = os.path.join(out_dir, f"devo_{tag}_{organ}_metric.csv")
    df.to_csv(csv_path)
    print(f"  wrote {csv_path}  (mean pearsonr={df.pearsonr.mean():.4f}, "
          f"{len(df)} groups)", flush=True)
    return df


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--organ', required=True,
                   choices=['brain', 'brain_unknown', 'intestine', 'lung', 'pancreas'])
    # Free-form: the fig3c scoring only looks for 'fine_tune' / 'zero_shot' / 'loo' in
    # its results dir, but comparing several fine-tunes side by side (e.g. the
    # orgA / orgA_all / orgA_loo_* arms) needs one descriptive tag per checkpoint.
    p.add_argument('--tag', required=True)
    p.add_argument('--test_dir', default=(MP.DS + '/devo_testsets/'))
    p.add_argument('--out_dir', default='results')
    p.add_argument('--num_steps', type=int, default=1000)
    a = p.parse_args()

    TEST_FILE = {
        'brain':          'hnoca_cleanedmeta_testset.zarr',
        'brain_unknown':  'hnoca_cleanedmeta_testset_unknown.zarr',
        'intestine':      'intestine_organoid_test_data.zarr',
        'lung':           'lung_organoid_test_data.zarr',
        'pancreas':       'pancreas_organoid_test_data.zarr',
    }[a.organ]

    run(a.model_path, a.test_dir, TEST_FILE, a.organ, a.tag, a.out_dir, a.num_steps)
