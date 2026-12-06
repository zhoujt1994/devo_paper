"""Inference of a Devo run on a morphogen test zarr (called by the Devo launchers, steps 3 and 4 of methods/4a_02_morphogen_heldout_combinations.md, step 3 of methods/4a_03_morphogen_background_transfer.md, step 3 of methods/4a_04_morphogen_cross_validation.md, step 4 of methods/4a_06_morphogen_heldout_dose.md).

With `--panel 1980 --split v3` (the only setting that the pipeline uses) the test zarr and the training zarr are
read from MORPH_TEST_ZARR and MORPH_TRAIN_ZARR. torch and numpy are seeded with DEVO_EVAL_SEED (default 0) before
sampling; DEVO_EVAL_SEED=none skips the seeding (the launcher of step 4 of methods/4a_02_morphogen_heldout_combinations.md samples without a seed).

Inputs:  --model_path (checkpoint), the two zarrs, the condition and stage tables of the environment.
Outputs: <out_dir>/morphogen_test_{generated,true,ctrl}_adata.h5ad (row aligned; obs `condition` = cocktail,
         `real_cell_type` = plate) and two tables of per-condition correlations that the paper does not use.

MORPHOGEN eval (FM): sample treated cells from control + target morphogen,
then score per condition (all-gene Pearson vs control baseline; DE-LFC
correlation top-50/100) split into ID (trained) vs OOD (held-out).

Mirrors devo_reproducibility/05-7.sample_morphogen.ipynb but with the FM model
(build_fm_model + FM rollout from eval_fm_organoid). Writes to results/:
  morphogen_test_{generated,true,ctrl}_adata.h5ad
  morphogen_allgene_pearson_by_condition.csv
  morphogen_de_correlation_by_condition.csv

Run with PYTHONPATH=$DEVO_PKG, CWD=repro2.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import argparse
import numpy as np
import pandas as pd
import zarr
import anndata as ad
from scipy.stats import pearsonr

from devo import utils
from eval_fm_organoid import build_fm_model, rollout

TEST_DIR = (MP.DS + "/devo_testsets/")
TEST_FILE = "morphogen_test_sets2.zarr"
TRAIN_ZARR = (MP.DS + "/devo_pretraining_sets/morphogen_train_sets2.zarr")


def id_conditions():
    """The set of morphogen conditions seen in fine-tuning (frame-1 gf)."""
    z = zarr.open(TRAIN_ZARR, mode='r')
    gf = np.asarray(z['growth_factor'][:]).astype(str)
    return set(gf[:, 1].tolist())


def rollout_chunked(model, diffusion, td, num_steps, chunk):
    """rollout() over row-slices of the test data, concatenated.

    One forward pass over the whole test set is fine
    at 16k rows and fails at 71k with `CUDA error: invalid configuration argument` --
    a kernel launch exceeding the grid limit, not an out-of-memory. Chunking is exact
    here: morphogen data is 2 frames, so the rollout is a single step and no cell
    depends on any other. (It would NOT be exact for a multi-frame autoregressive
    rollout only if cells interacted, which they do not -- each row is its own chain.)
    """
    n = td[0].shape[0]
    if chunk <= 0 or chunk >= n:
        return rollout(model, diffusion, td, num_steps=num_steps)
    out = []
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        print(f"  chunk {s}:{e} of {n}", flush=True)
        out.append(rollout(model, diffusion, tuple(x[s:e] for x in td),
                           num_steps=num_steps))
    import torch as _t
    return _t.cat(out, dim=0)


def per_condition_metrics(gen, true, ctrl, cond):
    """gen/true/ctrl: [N, G] arrays; cond: [N] condition strings.
    Returns two DataFrames: all-gene Pearson, DE-LFC correlation."""
    id_set = id_conditions()
    rows_p, rows_de = [], []
    for c in pd.unique(cond):
        m = (cond == c)
        if m.sum() < 3:
            continue
        g_mu, t_mu, c_mu = gen[m].mean(0), true[m].mean(0), ctrl[m].mean(0)
        split = 'ID' if c in id_set else 'OOD'
        # all-gene Pearson: generated-vs-true and control-vs-true baseline
        if np.std(g_mu) > 0 and np.std(t_mu) > 0:
            r_gen = pearsonr(g_mu, t_mu)[0]
            r_ctrl = pearsonr(c_mu, t_mu)[0] if np.std(c_mu) > 0 else np.nan
            rows_p.append([c, split, int(m.sum()), r_gen, r_ctrl])
        # DE log-fold-change (treated - control) correlation
        true_lfc = t_mu - c_mu
        gen_lfc = g_mu - c_mu
        if np.std(true_lfc) > 0 and np.std(gen_lfc) > 0:
            r_all = pearsonr(gen_lfc, true_lfc)[0]
            order = np.argsort(-np.abs(true_lfc))
            r50 = pearsonr(gen_lfc[order[:50]], true_lfc[order[:50]])[0]
            r100 = pearsonr(gen_lfc[order[:100]], true_lfc[order[:100]])[0]
            rows_de.append([c, split, int(m.sum()), r_all, r50, r100])
    df_p = pd.DataFrame(rows_p, columns=['condition', 'split', 'n', 'pearson_gen', 'pearson_ctrl'])
    df_de = pd.DataFrame(rows_de, columns=['condition', 'split', 'n', 'de_all', 'de_top50', 'de_top100'])
    return df_p, df_de


def main(model_path, tag, out_dir, num_steps, panel='1925', split='v1', chunk=8000):
    os.makedirs(out_dir, exist_ok=True)
    print(f"=== morphogen eval {tag} [panel {panel}, split {split}]: {model_path} ===", flush=True)
    global TEST_FILE, TRAIN_ZARR, TEST_DIR
    if panel == '1980':
        # The 1980-gene panel with the v3 split.
        # Its zarrs differ from every earlier one in three ways that matter to scoring:
        #   the pair is within ONE PLATE, so the control this eval writes out is the
        #   treated cell's own same-plate control;
        #   `real_cell_type` carries the PLATE, not final_clustering, so the output
        #   adatas can be grouped by (cocktail x plate) exactly as panel b needs;
        #   plate p2 is absent, because it has no control wells.
        if split != 'v3':
            raise SystemExit("--panel 1980 exists only with --split v3")
        _tz = os.environ["MORPH_TEST_ZARR"]
        TEST_DIR, TEST_FILE = os.path.dirname(_tz) + "/", os.path.basename(_tz)
        TRAIN_ZARR = os.environ["MORPH_TRAIN_ZARR"]
    elif panel == '2000':
        # The split suffix is NOT cosmetic: v2 moved cocktails between train and test,
        # so scoring a v2 checkpoint against the v1 test zarr would score it on
        # conditions it trained on.
        suf = "" if split == 'v1' else f"_{split}"
        TEST_FILE = f"morphogen_test_sets2_panel2000{suf}.zarr"
        # `common` is a scoring set only -- the cocktails held out by BOTH splits, so
        # a v1 and a v2 checkpoint can be compared on byte-identical inputs. It has no
        # train zarr of its own; id_conditions() is told about the union of the two
        # training sets, which is what "seen during training" means for either model.
        tsuf = "_v2" if split == 'common' else suf
        TRAIN_ZARR = (MP.DS + "/"
                      f"devo_pretraining_sets/morphogen_train_sets2_panel2000{tsuf}.zarr")
    elif split != 'v1':
        raise SystemExit("--split v2 only exists for --panel 2000")
    if panel != '1980' and split == 'v3':
        raise SystemExit("--split v3 only exists for --panel 1980")
    for p in (os.path.join(TEST_DIR, TEST_FILE), TRAIN_ZARR):
        if not os.path.exists(p):
            builder = ("lib/build_morphogen_zarr_v3.py"
                       if panel == '1980'
                       else f"MORPH_SPLIT={split} python build_morphogen_zarr_panel2000.py")
            raise SystemExit(f"missing {p} -- build it with {builder}")
    import torch as _torch
    _sd = os.environ.get("DEVO_EVAL_SEED", "0")
    if _sd != "none":          # "none": no seeding (inference/run_eval_morphogen1980_v3.sh)
        _sd = int(_sd)
        _torch.manual_seed(_sd); np.random.seed(_sd)
    print(f"  test zarr {TEST_DIR}{TEST_FILE}; train zarr {TRAIN_ZARR}; eval seed {_sd}", flush=True)
    model, diffusion = build_fm_model(model_path, gene_size=int(panel))
    td = utils.get_test_data(output_dir=TEST_DIR, output_name=TEST_FILE, disease=False, llm_model='GPT')
    videos = td[0]
    gf_label = td[9]           # [N,2] morphogen strings
    ct_label = td[14]          # [N,2] cell type

    generated = rollout_chunked(model, diffusion, td, num_steps, chunk)  # [N,1,G]
    gen = generated[:, 0, :].detach().cpu().numpy()
    true = videos[:, 1, :].detach().cpu().numpy()
    ctrl = videos[:, 0, :].detach().cpu().numpy()
    cond = np.asarray(gf_label[:, 1]).astype(str)

    # save adatas
    obs_t = pd.DataFrame({'condition': cond, 'real_cell_type': np.asarray(ct_label[:, 1]).astype(str)})
    ad.AnnData(X=gen, obs=obs_t.copy()).write(f"{out_dir}/morphogen_test_generated_adata.h5ad")
    ad.AnnData(X=true, obs=obs_t.copy()).write(f"{out_dir}/morphogen_test_true_adata.h5ad")
    ad.AnnData(X=ctrl, obs=pd.DataFrame({'condition': np.asarray(gf_label[:, 0]).astype(str),
                                         'real_cell_type': np.asarray(ct_label[:, 0]).astype(str)})
               ).write(f"{out_dir}/morphogen_test_ctrl_adata.h5ad")

    df_p, df_de = per_condition_metrics(gen, true, ctrl, cond)
    df_p.to_csv(f"{out_dir}/morphogen_allgene_pearson_by_condition.csv", index=False)
    df_de.to_csv(f"{out_dir}/morphogen_de_correlation_by_condition.csv", index=False)

    for split in ['ID', 'OOD']:
        s = df_p[df_p.split == split]
        sd = df_de[df_de.split == split]
        if len(s):
            print(f"  [{split}] {len(s)} conds | allgene r gen={s.pearson_gen.mean():.3f} "
                  f"ctrl={s.pearson_ctrl.mean():.3f} | DE all={sd.de_all.mean():.3f} "
                  f"top50={sd.de_top50.mean():.3f} top100={sd.de_top100.mean():.3f}", flush=True)
    print(f"  wrote metrics + adatas to {out_dir}/", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--tag', default='fine_tune')
    p.add_argument('--out_dir', default='results')
    p.add_argument('--num_steps', type=int, default=1000)
    p.add_argument('--panel', default='1925', choices=['1925', '1980', '2000'],
                   help="Gene panel the checkpoint was trained on. 2000 = the "
                        "wet-lab-covering DE panel (datasets/morphogen_panel2000.npy), "
                        "which also selects the matching test zarr.")
    p.add_argument('--split', default='v1', choices=['v1', 'v2', 'v3', 'common'],
                   help="Train/test split the checkpoint was trained on. v2 is the "
                        "SHH-stratified split (MORPH_SPLIT=v2); it moves cocktails "
                        "between train and test, so a v2 checkpoint scored against "
                        "the v1 test zarr is scored on its own training conditions. ")
    p.add_argument('--chunk', type=int, default=8000,
                   help="rows per forward pass. The whole set in one pass dies with "
                        "'CUDA error: invalid configuration argument' above ~16k rows; "
                        "0 disables chunking. Exact either way -- see rollout_chunked.")
    a = p.parse_args()
    main(a.model_path, a.tag, a.out_dir, a.num_steps, a.panel, a.split, a.chunk)
