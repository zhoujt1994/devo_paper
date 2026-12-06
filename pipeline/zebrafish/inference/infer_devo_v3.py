"""Step 7 of methods/4b_02_zebrafish_training_and_predictions.md. Devo inference for the tests of one held-out set. Source cells = the same 2,500 cells that draw d0 of the identity
reference uses (rng seed 1000 over the rows of the source condition), so model and floor are paired. DEVO_FM_STEPS=100;
the torch and numpy seeds are fixed per call.
  one step:  source stage -> target stage directly; drug [source token | target token]
  rollout:   when source stage != target stage, through every stage in between (18 -> 24 -> 36 -> 48 -> 72); the first
             step carries [source token | target token], later steps [target token | target token]
Tokens: control -> 'none', knockout -> its ESM-2 row (GPT_embeddings_drug_zscape.tsv). Conditioning on the scalar stage u only
(DEVO_NO_TEXT_EMBED=1).

Inputs:  checkpoint of step 2 of methods/4b_02_zebrafish_training_and_predictions.md, $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv, $DEVO_PAPER_WORK/zebrafish/data/tables/ (step 5 of methods/4b_01_zebrafish_atlas_and_designs.md),
         for the latent arms the latent basis of the embryo model (ZSCAPE_LATENT_BASIS)
Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_v3/pred_zm_<test>_<src>_<arm>[_roll]_<target>_unknown.npy, $DEVO_PAPER_WORK/zebrafish/models/manifests/<test>__<arm>.txt
Usage: python infer_devo_v3.py --ckpt <pt> --arm <gene_ft|gene_sc|lat_ft|lat_sc> --holdout <H1|H2|H2strict|H3|H4> [--tag_suffix _s1]
       (called by run_devo_infer.sh; needs the Devo package on PYTHONPATH and a GPU)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import argparse, os, sys, numpy as np, pandas as pd
os.makedirs(f'{B}/predictions_v3', exist_ok=True); os.makedirs(f'{B}/models/manifests', exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--arm', required=True)
ap.add_argument('--holdout', required=True); ap.add_argument('--tag_suffix', default=''); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
import devo_infer_common as C
env = {'DEVO_STAGE_EMBED_PATH': f'{B}/data/tables/GPT_embeddings_stage_alltime_zscape_UONLY.tsv', 'DEVO_NO_TEXT_EMBED': '1'}
if a.arm.startswith('lat'):
    env.update(DEVO_LATENT='ae', DEVO_LATENT_K='200', DEVO_LATENT_REC='5.0',
               DEVO_LATENT_BASIS=ZC.LATENT_BASIS)
C.setup_env(env, stage_u_path=f'{B}/data/tables/stage_U_label_v2_alltime_zscape.tsv'); os.environ['DEVO_FM_STEPS'] = '100'
import torch
assert torch.cuda.is_available()
cond = C.Cond(species='zebrafish'); model, diffusion = C.build_model(a.ckpt)
drug = pd.read_csv(f'{B}/data/tables/GPT_embeddings_drug_zscape.tsv', sep='\t', index_col=0)
dvec = lambda d: drug.loc[f'zebrafish_drug_{d}'].values.astype(np.float32)
STG = [18, 24, 36, 48, 72]
def step(X, h0, h1, d0, d1):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cd = cond.pair(n=len(X), src_stage=f'hours postfertilization {h0}', tgt_stage=f'hours postfertilization {h1}', src_disease='healthy',
                   tgt_disease='healthy', src_gf='unknown', tgt_gf='unknown', device='cuda')
    d = np.concatenate([np.tile(dvec(d0), (len(X), 1)), np.tile(dvec(d1), (len(X), 1))], axis=1)
    assert tuple(cd['drug'].shape) == d.shape; cd['drug'] = torch.from_numpy(d).to('cuda')
    Y = C.one_step(model, diffusion, torch.from_numpy(np.ascontiguousarray(X, np.float32)).to('cuda'), cd).astype(np.float32)
    assert np.isfinite(Y).all() and not np.allclose(Y, X)
    return Y
T = pd.read_csv(f'{B}/splits/v3/tests.csv'); T = T[T.holdout == a.holdout]
X_all = ZC.adata().X; arm = a.arm + a.tag_suffix; lines = {}
for r in T.itertuples():
    ix = ZC.rows_of(r.source); rng = np.random.default_rng(1000)
    X = np.asarray(X_all[np.sort(rng.choice(ix, min(2500, len(ix)), replace=False))].toarray(), np.float32)
    k, h = r.ko, int(r.hpf); h0 = int(r.source_hpf)
    dsrc = r.source.split('@')[0].split('~')[0]; dsrc = 'none' if dsrc == 'control' else dsrc; dtgt = 'none' if k == 'control' else k
    short = r.test.split('_')[0] + r.test.split('_')[1].replace('x', ''); st = r.source.replace('@', '').replace('~', 'p').replace('+', '')
    outs = {f'zm_{short}_{st}_{arm}': step(X, h0, h, dsrc, dtgt)}
    if h0 != h:
        path = [s for s in STG if h0 <= s <= h]; Y = X
        for i in range(len(path) - 1):
            Y = step(Y, path[i], path[i + 1], dsrc if i == 0 else dtgt, dtgt)
        outs[f'zm_{short}_{st}_{arm}_roll'] = Y
    for tag, Y in outs.items():
        np.save(f'{B}/predictions_v3/pred_{tag}_{r.target}_unknown.npy', Y); lines.setdefault(r.test, []).append(f'{tag}|{r.target}|{r.source}')
    print(r.test, r.target, '<-', r.source, list(outs), flush=True)
for t, L in lines.items():
    open(f'{B}/models/manifests/{t}__{arm}.txt', 'w').write('\n'.join(L) + '\n')
print('DEVO_INFER_DONE', a.holdout, arm, sum(len(v) for v in lines.values()))
