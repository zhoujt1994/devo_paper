"""Step 6 of methods/4b_02_zebrafish_training_and_predictions.md. Reference predictions (floors and ceiling) for one test of splits/v3/tests.csv. Gene space, 2,500 cells, 3 draws
(seed 1000+d). Averages use the training conditions of the held-out set only. Knockout effects are taken against
plate-matched controls of the same stage (control@h~<plates of that knockout>), which is the S1 source definition.
  S1 tests (1, 3):  identity = the S1 source cells; mean_other_ko = S1 cells + mean over training knockouts k' at h of
                    (PB(k'@h) - PB(plate-matched control@h of k')); mean_same_ko = S1 cells + mean over the training
                    stages s of the knockout of (PB(ko@s) - PB(plate-matched control@s)); nearest_stage = same knockout at its
                    nearest training stage (log hpf, tie -> earlier)
  S2 tests (2, 5):  identity = the S2 source cells; ctrl_tgtstage = plate-matched control@h when control@h is in training;
                    nearest_stage as above
  H4 tests (6, 7):  identity = source (6: copy of the last given stage; 7: 18 hpf controls); last_effect = own-plate control@h
                    cells + (PB(ko@last given) - PB(its plate-matched control)); mean_other_ko = own-plate control@h cells + mean
                    training-knockout effect at h; ctrl_tgtstage; nearest_stage (= ko@24, the copy, in test 7)
  S3 test (4):      identity = ko@36 cells (the source); neighbour_mean = half ko@36 + half ko@72 when ko@72 exists
  all:              ceiling = embryo half A of the target, scored against half B
Tag = z3_<test number><held-out set>_<source>_<baseline>_d<d>  (for example z3_1H1S1_identity_d0)

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv, $DEVO_PAPER_WORK/zebrafish/splits/v3/<H>.json
Outputs: $DEVO_PAPER_WORK/zebrafish/predictions_v3/pred_<tag>_<target>_unknown.npy, $DEVO_PAPER_WORK/zebrafish/baselines/manifests_v3/<test>.txt
Usage: python pipeline/zebrafish/inference/gen_baselines_v3.py <test>      (for example 7_H4xS2; resources used: 2 CPU, 16 GB, 1 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, json, numpy as np, pandas as pd
P = f'{B}/predictions_v3'; N = 2500; os.makedirs(P, exist_ok=True); os.makedirs(f'{B}/baselines/manifests_v3', exist_ok=True); test = sys.argv[1]
T = pd.read_csv(f'{B}/splits/v3/tests.csv'); T = T[T.test == test]
a = ZC.adata(); X = a.X
plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
_pb = {}
def PB(c):
    if c not in _pb: _pb[c] = np.asarray(X[ZC.rows_of(c)].mean(0)).ravel().astype(np.float32)
    return _pb[c]
def pm_ctrl(cond):
    k, h = cond.split('@'); pl = sorted(set(plate[ZC.rows_of(cond)]))
    try:
        ix = ZC.rows_of(f'control@{h}~' + '+'.join(pl)); return f'control@{h}~' + '+'.join(pl) if len(ix) >= 300 else f'control@{h}'
    except KeyError:
        return f'control@{h}'
def cells(c, n, rng):
    ix = ZC.rows_of(c); tk = np.sort(rng.choice(ix, min(n, len(ix)), replace=False))
    return np.asarray(X[tk].toarray(), np.float32)
out_lines = []; short = test.split('_')[0] + test.split('_')[1].replace('x', '')
for r in T.itertuples():
    train = set(json.load(open(f'{B}/splits/v3/{r.holdout}.json'))['train'])
    k, h = r.ko, int(r.hpf); kst = sorted(int(c.split('@')[1]) for c in train if c.split('@')[0] == k)
    for d in range(3):
        rng = np.random.default_rng(1000 + d); O = {'identity': cells(r.source, N, rng)}
        if r.source_kind == 'S1' and k != 'control':
            others = [c for c in train if c.endswith(f'@{h}') and c.split('@')[0] not in ('control', k)]
            if others: O['mean_other_ko'] = O['identity'] + np.mean([PB(c) - PB(pm_ctrl(c)) for c in others], 0)[None]
            if kst: O['mean_same_ko'] = O['identity'] + np.mean([PB(f'{k}@{s}') - PB(pm_ctrl(f'{k}@{s}')) for s in kst], 0)[None]
        if r.source_kind == 'S2' and f'control@{h}' in train:
            O['ctrl_tgtstage'] = cells(pm_ctrl(r.target), N, rng)
        if r.source_kind in ('S1', 'S2') and kst and k != 'control':
            ns = min(kst, key=lambda s: (abs(np.log(s) - np.log(h)), s)); O['nearest_stage'] = cells(f'{k}@{ns}', N, rng)
        if r.source_kind in ('S1', 'S2') and k == 'control' and kst:
            ns = min(kst, key=lambda s: (abs(np.log(s) - np.log(h)), s)); O['nearest_stage'] = cells(f'control@{ns}', N, rng)
        if r.holdout == 'H4':   # the given stages of k are in training, the target stage is not
            last = f'{k}@{max(kst)}'; ct = cells(pm_ctrl(r.target), N, rng)          # own-plate control cells at the target stage
            O['last_effect'] = ct + (PB(last) - PB(pm_ctrl(last)))[None]            # last given stage's effect + control trajectory
            others = [c for c in train if c.endswith(f'@{h}') and c.split('@')[0] not in ('control', k)]
            O['mean_other_ko'] = ct + np.mean([PB(c) - PB(pm_ctrl(c)) for c in others], 0)[None]
            if r.source_kind == 'S3': O['ctrl_tgtstage'] = ct                       # (S2 tests get it from the branch above)
        if r.source_kind == 'S3' and f'{k}@72' in train:
            O['neighbour_mean'] = np.vstack([cells(f'{k}@36', N // 2, rng), cells(f'{k}@72', N // 2, rng)])
        src_tag = r.source.replace('@', '').replace('~', 'p').replace('+', '')
        for name, M in O.items():
            assert M.shape[1] == 1925 and np.isfinite(M).all()
            tag = f'z3_{short}_{src_tag}_{name}_d{d}'
            np.save(f'{P}/pred_{tag}_{r.target}_unknown.npy', M); out_lines.append(f'{tag}|{r.target}|{r.source}')
        tag = f'z3_{short}_{src_tag}_ceiling_d{d}'
        np.save(f'{P}/pred_{tag}_{r.target}#B_unknown.npy', cells(r.target + '#A', N, rng)); out_lines.append(f'{tag}|{r.target}#B|{r.source}')
    print(r.target, '<-', r.source, sorted(O), flush=True)
open(f'{B}/baselines/manifests_v3/{test}.txt', 'w').write('\n'.join(out_lines) + '\n'); print('GEN_DONE', test, len(out_lines))
