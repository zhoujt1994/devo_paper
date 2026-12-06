"""Step 1 of methods/4b_05_zebrafish_tissue_defects.md. Devo time course (Figure 4I): direct prediction from 18-hpf control cells to a dense grid of target times, for
control and for the knockouts tbx16+msgn1 and cdx4+cdx1a of held-out set H4 (trained on their stages up to 24 hpf).
Same construction as step() of infer_devo_v3.py (same source cells: rng seed 1000 over the source rows, 2,500 cells;
DEVO_FM_STEPS=100; u only; drug = [source token | target token]). The only change: the target u is set directly, by linear
interpolation in hpf between the measured stages of stage_U_label_v2_alltime_zscape.tsv (18 0.44, 24 0.50, 36 0.53, 48 0.58).
The stage text embedding is unused under DEVO_NO_TEXT_EMBED=1, so the text of 36 hpf is passed as a placeholder.

Inputs:  checkpoint runs/output_zs_lat_sc_H4_s<seed>/model_step030000.pt (step 2 of methods/4b_02_zebrafish_training_and_predictions.md), $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad,
         $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv, $DEVO_PAPER_WORK/zebrafish/data/tables/ (step 5 of methods/4b_01_zebrafish_atlas_and_designs.md), latent basis of the embryo model (ZSCAPE_LATENT_BASIS)
Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_tc/tc_lat_sc_<seed_tag>_<ko>_t<hpf>.npy   (3 conditions x 7 times per seed)
Usage: python infer_devo_tc.py --ckpt <pt> --seed_tag s42          (called by run_devo_tc.sh; GPU)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import argparse, os, sys, numpy as np, pandas as pd
os.makedirs(f'{B}/predictions_tc', exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--seed_tag', required=True); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
import devo_infer_common as C
env = {'DEVO_STAGE_EMBED_PATH': f'{B}/data/tables/GPT_embeddings_stage_alltime_zscape_UONLY.tsv', 'DEVO_NO_TEXT_EMBED': '1',
       'DEVO_LATENT': 'ae', 'DEVO_LATENT_K': '200', 'DEVO_LATENT_REC': '5.0',
       'DEVO_LATENT_BASIS': ZC.LATENT_BASIS}
C.setup_env(env, stage_u_path=f'{B}/data/tables/stage_U_label_v2_alltime_zscape.tsv'); os.environ['DEVO_FM_STEPS'] = '100'
import torch
assert torch.cuda.is_available()
cond = C.Cond(species='zebrafish'); model, diffusion = C.build_model(a.ckpt)
drug = pd.read_csv(f'{B}/data/tables/GPT_embeddings_drug_zscape.tsv', sep='\t', index_col=0)
dvec = lambda d: drug.loc[f'zebrafish_drug_{d}'].values.astype(np.float32)
HP = [18, 24, 36, 48]; U = [cond.stage_u(f'hours postfertilization {h}') for h in HP]
GRID = [20, 22, 24, 27, 30, 33, 36]; KOS = ['control', 'tbx16+msgn1', 'cdx4+cdx1a']
T = pd.read_csv(f'{B}/splits/v3/tests.csv'); T = T[T.test == '7_H4xS2']
X_all = ZC.adata().X; done = 0
for k in KOS:
    src = 'control@18' if k == 'control' else T[T.ko == k].source.iloc[0]; assert src.startswith('control@18'), src
    ix = ZC.rows_of(src); rng = np.random.default_rng(1000)
    X = np.asarray(X_all[np.sort(rng.choice(ix, min(2500, len(ix)), replace=False))].toarray(), np.float32)
    for h in GRID:
        u = float(np.interp(h, HP, U)); torch.manual_seed(a.seed); np.random.seed(a.seed)
        cd = cond.pair(n=len(X), src_stage='hours postfertilization 18', tgt_stage='hours postfertilization 36', src_disease='healthy',
                       tgt_disease='healthy', src_gf='unknown', tgt_gf='unknown', device='cuda')
        if h == 36: assert abs(float(cd['stage_u'][0, 1]) - u) < 1e-6      # the grid end reproduces the call of infer_devo_v3.py
        cd['stage_u'][:, 1] = u
        dt = 'none' if k == 'control' else k
        d = np.concatenate([np.tile(dvec('none'), (len(X), 1)), np.tile(dvec(dt), (len(X), 1))], axis=1)
        assert tuple(cd['drug'].shape) == d.shape; cd['drug'] = torch.from_numpy(d).to('cuda')
        Y = C.one_step(model, diffusion, torch.from_numpy(X).to('cuda'), cd).astype(np.float32)
        assert np.isfinite(Y).all() and not np.allclose(Y, X)
        np.save(f'{B}/predictions_tc/tc_lat_sc_{a.seed_tag}_{k}_t{h}.npy', Y); done += 1
        print(k, h, round(u, 4), Y.shape, flush=True)
assert done == len(GRID) * len(KOS)
print('TC_INFER_DONE', a.seed_tag, done)
