"""Step 8 of methods/4b_02_zebrafish_training_and_predictions.md. STATE inference for one zebrafish training: model.predict_step with ctrl_cell_emb = the source cells in order and
pert_emb from pert_features.pt; the latent output is the gene prediction because embed_key = X_hvg (STATE_USE_LATENT=1).
The script stops if every prediction equals its input. Source cells = draw d0 of the identity reference (seed 1000).

Inputs:  STATE checkpoint (step 4 of methods/4b_02_zebrafish_training_and_predictions.md), $DEVO_PAPER_WORK/zebrafish/state/<TRN>/data/pert_features.pt and labels_infer.csv (step 3 of methods/4b_02_zebrafish_training_and_predictions.md),
         $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad
Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_v3/pred_zm_<test>_<src>_state[_s<seed>]_<target>_unknown.npy, $DEVO_PAPER_WORK/zebrafish/models/manifests/<test>__state[_s<seed>].txt
Usage: TRN=<H1S1|...> STATE_CKPT=<ckpt> [TAG_SUFFIX=_s1] python infer_state_v3.py     (called by run_state_infer.sh; GPU)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, sys, numpy as np, pandas as pd, torch
os.makedirs(f'{B}/predictions_v3', exist_ok=True); os.makedirs(f'{B}/models/manifests', exist_ok=True)
TRN = os.environ['TRN']; CKPT = os.environ['STATE_CKPT']; SUF = os.environ.get('TAG_SUFFIX', '')
torch.manual_seed(42)
from state.tx.models.state_transition import StateTransitionPerturbationModel
model = StateTransitionPerturbationModel.load_from_checkpoint(CKPT); model.eval(); dev = next(model.parameters()).device
SET_LEN = getattr(model, 'cell_sentence_len', 512); assert getattr(model, 'batch_encoder', None) is None
pm = torch.load(f'{B}/state/{TRN}/data/pert_features.pt', map_location='cpu', weights_only=False)
X_all = ZC.adata().X
@torch.no_grad()
def predict(X, label):
    vec = torch.as_tensor(np.asarray(pm[label], np.float32)); out = np.empty_like(X)
    for s in range(0, len(X), SET_LEN):
        e = min(s + SET_LEN, len(X)); w = e - s
        bo = model.predict_step({'ctrl_cell_emb': torch.tensor(X[s:e], device=dev), 'pert_emb': vec.unsqueeze(0).repeat(w, 1).to(dev),
                                 'pert_name': [label] * w}, batch_idx=0, padded=False)
        out[s:e] = bo['preds'].detach().cpu().numpy().astype(np.float32)
    return out
L = pd.read_csv(f'{B}/state/{TRN}/labels_infer.csv'); lines = {}; md = 0.0
for r in L.itertuples():
    ix = ZC.rows_of(r.source); ix = np.sort(np.random.default_rng(1000).choice(ix, min(2500, len(ix)), replace=False))
    X = np.asarray(X_all[ix].toarray(), np.float32); Y = predict(X, r.label); md = max(md, float(np.abs(Y - X).max())); assert np.isfinite(Y).all()
    short = r.test.split('_')[0] + r.test.split('_')[1].replace('x', ''); st = r.source.replace('@', '').replace('~', 'p').replace('+', '')
    tag = f'zm_{short}_{st}_state{SUF}'; np.save(f'{B}/predictions_v3/pred_{tag}_{r.target}_unknown.npy', Y); lines.setdefault(r.test, []).append(f'{tag}|{r.target}|{r.source}')
if md == 0.0: sys.exit('PASSTHROUGH: every prediction equals its input')
for t, ls in lines.items(): open(f'{B}/models/manifests/{t}__state{SUF}.txt', 'w').write('\n'.join(ls) + '\n')
print('STATE_INFER_DONE', TRN, sum(len(v) for v in lines.values()))
