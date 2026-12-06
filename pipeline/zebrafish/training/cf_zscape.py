"""Steps 5 (train) and 9 (predict) of methods/4b_02_zebrafish_training_and_predictions.md. CellFlow on the zebrafish knockout atlas, in gene space (1,925-gene lognorm, sample_rep 'X'),
with the architecture of the zebrafish tutorial of CellFlow (otfm, 3x2048 / 3x4096, attention_token pooling over the two gene
slots, cond_output_dropout 0.9, constant_noise 0.5, match_linear eps 0.5) and its gene tokens (zesta.h5ad uns['gene_embeddings'],
2,560-d). Time covariate = the scalar developmental time u of step 5 of methods/4b_01_zebrafish_atlas_and_designs.md, not log(hpf).
Trainings (splits/v3):
  H1S1 / H2S1 / H2strictS1  split = stage x hash plate; control = the controls of that plate at that stage (S1); targets = knockouts
                            on that plate at that stage; sample covariate u_tgt
  H1S2 / H4S2               no split; control = control@18; targets = every training condition at t > 18; sample covariate u_tgt
  H3S3 / H4S3               split = <condition>@<s>; control = the cells of that condition at s; targets = the same condition at
                            every training t > s; sample covariates u_tgt, u_src
Cells capped at 8,000 per condition (seed 0). Batch 2048. Training in chunks of CHUNK iterations; after each chunk one rolling
checkpoint is written (save to a temporary folder, then rename), and a probe is logged: energy distance in the control PCA
on 6 training conditions and on up to 6 test targets (reported only). predict uses max_steps=4096, throw=True.
Values used by the paper: TOTAL=80000, CHUNK=20000, model seed CF_SEED = 0 (run name without suffix), 1, 2.
The early-stop option (CF_EARLY_STOP=1, rule in stoprule.py) is off by default; see the Notes of methods/4b_02_zebrafish_training_and_predictions.md for how 80,000 was chosen.
The modes `smoke` and `build` and the variable CF_TEST are code-path checks on small data and are not part of the chain.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/v3/, $DEVO_PAPER_WORK/zebrafish/data/tables/stage_U_label_v2_alltime_zscape.tsv (step 5 of methods/4b_01_zebrafish_atlas_and_designs.md),
         $DEVO_PAPER_WORK/zebrafish/embedding/ctrl_pca_portable.npz (step 2 of methods/4b_01_zebrafish_atlas_and_designs.md), $DEVO_PAPER_DATA/zscape/zesta.h5ad
Outputs: train:   $DEVO_PAPER_WORK/zebrafish/cellflow/<TRN>[_s<seed>]/{rolling/, rolling_state.json, val_curve.csv}
         predict: $DEVO_PAPER_WORK/zebrafish/predictions_v3/pred_zm_<test>_<src>_cellflow[_s<seed>]_<target>_unknown.npy,
                  $DEVO_PAPER_WORK/zebrafish/models/manifests/<test>__cellflow[_s<seed>].txt
Usage: cf_zscape.py train <TRN> <TOTAL> <CHUNK>  |  cf_zscape.py predict <TRN>          (called by run_cf.sh; GPU)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, sys, json, time, glob, shutil, numpy as np, pandas as pd, anndata as ad, joblib
mode, TRN = sys.argv[1], sys.argv[2]
H = {'H1S1': 'H1', 'H2S1': 'H2', 'H2strictS1': 'H2strict', 'H1S2': 'H1', 'H3S3': 'H3', 'H4S3': 'H4', 'H4S2': 'H4'}[TRN]
LAY = {'H4S3': 'H3S3', 'H4S2': 'H1S2'}.get(TRN, TRN)   # H4 uses the H3S3 / H1S2 source layouts
TEST = os.environ.get('CF_TEST', '0') == '1'   # code-path check: small data and network, separate output folder
CFSEED = int(os.environ.get('CF_SEED', '0')); SSUF = f'_s{CFSEED}' if CFSEED else ''   # model seed only (data subsample and probes are fixed); folder cellflow/<TRN>_s<seed>, method cellflow_s<seed>
OUT = f'{B}/cellflow{"_test" + os.environ.get("CF_TEST_TAG", "") if TEST else ""}/{TRN}{SSUF}'; os.makedirs(OUT, exist_ok=True); CAP = 200 if TEST else 8000; MAXS = 4096; NSRC = 64 if TEST else 2500
train = json.load(open(f'{B}/splits/v3/{H}.json'))['train']; T = pd.read_csv(f'{B}/splits/v3/tests.csv')
u = pd.read_csv(f'{B}/data/tables/stage_U_label_v2_alltime_zscape.tsv', sep='\t', index_col=0).iloc[:, 0]
U = lambda h: np.float32(u[f'zebrafish_hours postfertilization {h}'])
a = ZC.adata(); X = a.X; plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
z = ad.read_h5ad(f'{ZC.DL}/zesta.h5ad', backed='r'); GE = {k: np.asarray(v, np.float32) for k, v in z.uns['gene_embeddings'].items()}
g12 = lambda k: (k.split('+') + ['control'])[:2] if k != 'control' else ['control', 'control']
conds = [(c.split('@')[0], int(c.split('@')[1])) for c in train]
rng = np.random.default_rng(0)
def take(ix, cap=None): cap = cap or CAP; return np.sort(rng.choice(ix, min(cap, len(ix)), replace=False))
def block(ix, ctrl, split, k, ht, hs=None):
    o = pd.DataFrame({'control': ctrl, 'split': split, 'gene_target_1': g12(k)[0], 'gene_target_2': g12(k)[1], 'u_tgt': U(ht)}, index=np.arange(len(ix)))   # every value is a scalar -> explicit index
    if LAY == 'H3S3': o['u_src'] = U(hs)
    o['condition'] = f'{k}@{ht}' + (f'|from{hs}' if hs is not None and LAY == 'H3S3' else '')
    return np.asarray(X[ix].toarray(), np.float32), o
def build():
    Xs, O = [], []; seen = set()
    if TRN.endswith('S1'):
        for k, h in conds:
            if k == 'control': continue
            for p in sorted(set(plate[ZC.rows_of(f'{k}@{h}')])):
                ki = ZC.rows_of(f'{k}@{h}'); ki = ki[plate[ki] == p]
                try: ci = ZC.rows_of(f'control@{h}~{p}')
                except KeyError: ci = ZC.rows_of(f'control@{h}')
                sp = f'hpf{h}_{p}'
                todo = ((take(ki), False, k),) if sp in seen else ((take(ci), True, 'control'), (take(ki), False, k)); seen.add(sp)   # controls once per split
                for ix, c, kk in todo:
                    x, o = block(ix, c, sp, kk, h); Xs.append(x); O.append(o)
    elif LAY == 'H1S2':
        x, o = block(take(ZC.rows_of('control@18'), 4 * CAP), True, 'all', 'control', 18); Xs.append(x); O.append(o)
        for k, h in conds:
            if h > 18: x, o = block(take(ZC.rows_of(f'{k}@{h}')), False, 'all', k, h); Xs.append(x); O.append(o)
    else:
        for k, s in conds:
            later = sorted(t for kk, t in conds if kk == k and t > s)
            if not later: continue
            x, o = block(take(ZC.rows_of(f'{k}@{s}')), True, f'{k}@{s}', k, s, s); Xs.append(x); O.append(o)
            for t in later: x, o = block(take(ZC.rows_of(f'{k}@{t}')), False, f'{k}@{s}', k, t, s); Xs.append(x); O.append(o)
    obs = pd.concat(O, ignore_index=True); obs.index = obs.index.astype(str)
    A = ad.AnnData(X=np.vstack(Xs), obs=obs); A.uns['gene_embeddings'] = GE
    for c in ('split', 'gene_target_1', 'gene_target_2', 'condition'): A.obs[c] = A.obs[c].astype('category')
    return A
import cellflow, functools
from cellflow.utils import match_linear
def make_model(A):
    cf = cellflow.model.CellFlow(A, solver='otfm')
    sc = ('u_tgt', 'u_src') if LAY == 'H3S3' else ('u_tgt',)
    cf.prepare_data(sample_rep='X', control_key='control', perturbation_covariates={'genetic_perturbation': ('gene_target_1', 'gene_target_2')},
                    perturbation_covariate_reps={'genetic_perturbation': 'gene_embeddings'}, sample_covariates=sc,
                    split_covariates=None if LAY == 'H1S2' else ['split'], max_combination_length=2, null_value=0.0)
    cf.prepare_model(condition_mode='deterministic', regularization=0.0, pooling='attention_token',
                     layers_before_pool={'genetic_perturbation': {'layer_type': 'mlp', 'dims': [512, 512], 'dropout_rate': 0.0},
                                         **{c: {'layer_type': 'mlp', 'dims': [512, 512], 'dropout_rate': 0.0} for c in sc}},
                     layers_after_pool={'layer_type': 'mlp', 'dims': [1024, 1024], 'dropout_rate': 0.0}, condition_embedding_dim=256,
                     cond_output_dropout=0.9, hidden_dims=[64] if TEST else [2048, 2048, 2048], decoder_dims=[64] if TEST else [4096, 4096, 4096],
                     probability_path={'constant_noise': 0.5}, match_fn=functools.partial(match_linear, epsilon=0.5, tau_a=1.0, tau_b=1.0), seed=CFSEED)
    return cf
def src_adata(source_cond, k, ht, hs, n=None, seed=1000):
    n = n or NSRC
    ix = ZC.rows_of(source_cond); ix = np.sort(np.random.default_rng(seed).choice(ix, min(n, len(ix)), replace=False))
    sp = 'all' if LAY == 'H1S2' else (f'{k}@{hs}' if LAY == 'H3S3' else f'hpf{ht}_{source_cond.split("~")[1].split("+")[0] if "~" in source_cond else "x"}')
    x, o = block(ix, True, sp, k, ht, hs); o.index = o.index.astype(str); S = ad.AnnData(X=x, obs=o); S.uns['gene_embeddings'] = GE; return S   # predict reads the token table from adata.uns
def predict(cf, source_cond, k, ht, hs):
    A = src_adata(source_cond, k, ht, hs)
    P = cf.predict(A, covariate_data=A.obs.iloc[[0]], sample_rep='X', condition_id_key='condition', max_steps=MAXS, throw=True)
    assert len(P) == 1; return np.asarray(next(iter(P.values())), np.float32).reshape(len(A), -1)
m = np.load(f'{B}/embedding/ctrl_pca_portable.npz'); keep = np.isin(np.asarray(a.var_names), m['genes_kept']); NS = int(m['n_sig'])
proj = lambda Y: (((Y[:, keep] - m['mean']) / m['scale'] - m['pca_mean']) @ m['components'].T)[:, :NS].astype(np.float64)   # = scaler+PCA of embedding/ctrl_pca.joblib
def ed(x, y):
    mm = lambda p, q: float(((p**2).sum(1)[:, None] + (q**2).sum(1)[None, :] - 2 * p @ q.T).mean()); return 2 * mm(x, y) - mm(x, x) - mm(y, y)
def probe(cf, items):
    out = []
    for src, tgt, k, ht, hs in items:
        Y = predict(cf, src, k, ht, hs); R = np.asarray(X[np.sort(np.random.default_rng(0).choice(ZC.rows_of(tgt), min(NSRC, len(ZC.rows_of(tgt))), replace=False))].toarray(), np.float32)
        out.append(ed(proj(Y), proj(R)))
    return float(np.mean(out))
def test_items():
    r = T[(T.holdout == H) & (T.source_kind == {'H1S1': 'S1', 'H2S1': 'S1', 'H2strictS1': 'S1', 'H1S2': 'S2', 'H3S3': 'S3'}[LAY])]
    if LAY == 'H1S2': r = r[r.source_hpf == 18]
    return [(x.source, x.target, x.ko, int(x.hpf), int(x.source_hpf)) for x in r.itertuples()], r
if mode == 'smoke':   # CPU end-to-end smoke: tiny subsample, 20 iterations, then predict every test input (catches predict-time errors)
    CAP = 300; A = build(); cf = make_model(A); cf.train(num_iterations=20, batch_size=256); items, r = test_items(); n = 0
    for src, tgt, k, ht, hs in items:
        Y = predict(cf, src, k, ht, hs); assert np.isfinite(Y).all() and Y.shape[1] == 1925; n += 1
    print('CF_SMOKE_OK', TRN, n, flush=True); sys.exit(0)
if mode == 'build':   # CPU smoke test: build the training AnnData, run prepare_data, and build every prediction input (no training)
    A = build(); print('train adata', A.shape, A.obs.condition.nunique(), 'conditions;', A.obs.split.nunique(), 'splits; controls', int(A.obs.control.sum()), flush=True)
    cf = cellflow.model.CellFlow(A, solver='otfm'); sc = ('u_tgt', 'u_src') if LAY == 'H3S3' else ('u_tgt',)
    cf.prepare_data(sample_rep='X', control_key='control', perturbation_covariates={'genetic_perturbation': ('gene_target_1', 'gene_target_2')},
                    perturbation_covariate_reps={'genetic_perturbation': 'gene_embeddings'}, sample_covariates=sc,
                    split_covariates=None if LAY == 'H1S2' else ['split'], max_combination_length=2, null_value=0.0)
    items, r = test_items(); n = 0
    for src, tgt, k, ht, hs in items:
        S = src_adata(src, k, ht, hs); assert S.obs.control.all() and len(S) > 0; n += 1
        if LAY != 'H1S2' and S.obs.split.iloc[0] not in set(A.obs.split.astype(str)): print('  note: prediction split not among training splits:', S.obs.split.iloc[0], flush=True)
    print('CF_BUILD_OK', TRN, 'prediction inputs', n, flush=True); sys.exit(0)
if mode == 'train':
    TOTAL, CHUNK = int(sys.argv[3]), int(sys.argv[4]); A = build(); print('train adata', A.shape, A.obs.condition.nunique(), 'conditions', flush=True)
    ck = f'{OUT}/rolling'; done = 0; cf = make_model(A)
    if os.path.exists(f'{OUT}/rolling_state.json') and glob.glob(f'{ck}/*'):
        st = json.load(open(f'{OUT}/rolling_state.json')); old = cellflow.model.CellFlow.load(glob.glob(f'{ck}/*.pkl')[0])
        cf = old; done = st['done']; print('resumed at', done, flush=True)
        if st.get('stopped_early'): print('already stopped early at', done, '- nothing to do', flush=True); sys.exit(0)
    rows = [x for x in A.obs[~A.obs.control].drop_duplicates('condition').itertuples()]
    rs = np.random.default_rng(1).choice(len(rows), min(6, len(rows)), replace=False)
    tr_items = []
    for i in rs:
        x = rows[i]; k = x.gene_target_1 if x.gene_target_2 == 'control' else f'{x.gene_target_1}+{x.gene_target_2}'; k = 'control' if k == 'control' else k
        ht = int(str(x.condition).split('@')[1].split('|')[0])
        if TRN.endswith('S1'): src, hs = f'control@{ht}~{x.split.split("_")[1]}', ht
        elif LAY == 'H1S2': src, hs = 'control@18', 18
        else: hs = int(str(x.split).split('@')[1]); src = f'{k}@{hs}'
        tr_items.append((src, f'{k}@{ht}', k, ht, hs))
    te_items, _ = test_items(); te_items = te_items[:6]; t0 = time.time()
    log = open(f'{OUT}/val_curve.csv', 'a')
    # Early stop (off by default, CF_EARLY_STOP=1 enables): the model of every chunk is kept (ck_<it>), older ones are pruned except
    # the current candidate of the stop rule; when stoprule.check fires, the candidate becomes `rolling`, converged.json is written,
    # and training ends.
    ES = os.environ.get('CF_EARLY_STOP', '0') == '1'
    import stoprule
    while done < TOTAL:
        t1 = time.time(); cf.train(num_iterations=CHUNK, batch_size=64 if TEST else 2048); done += CHUNK; it_s = CHUNK / (time.time() - t1)
        e_tr, e_te = probe(cf, tr_items), probe(cf, te_items)
        log.write(f'{done},{time.time()-t0:.0f},{it_s:.2f},{e_tr:.4f},{e_te:.4f}\n'); log.flush()
        print(f'VAL iter={done} it/s={it_s:.1f} edist_train={e_tr:.3f} edist_test={e_te:.3f}', flush=True)
        tmp = f'{OUT}/ck_tmp'; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); cf.save(tmp, file_prefix='cf', overwrite=True)   # save() needs the dir to exist
        if ES:
            os.rename(tmp, f'{OUT}/ck_{done}')
            v = pd.read_csv(f'{OUT}/val_curve.csv', header=None, names=['it', 'sec', 'its', 'tr', 'te']).drop_duplicates('it', keep='last')
            stop, i, tol = stoprule.check(v.tr.values); cand = int(v.it.values[i]) if i is not None else done
            # keep every point that can be the converged point at THIS or the NEXT check: argmin of y[:-2] (now) and of y[:-1] (next
            # check's y[:-2]), the overall argmin, and the last 2.
            yy = v.tr.values; keepset = {int(v.it.values[int(np.argmin(yy[:m]))]) for m in (len(yy) - 2, len(yy) - 1, len(yy)) if m >= 1}
            keepset |= {*[int(a) for a in v.it.values[-2:]], cand}
            for d in glob.glob(f'{OUT}/ck_[0-9]*'):
                if int(d.rsplit('_', 1)[1]) not in keepset: shutil.rmtree(d, ignore_errors=True)
            if stop:
                shutil.rmtree(ck, ignore_errors=True); os.rename(f'{OUT}/ck_{cand}', ck); json.dump({'done': cand, 'stopped_early': True}, open(f'{OUT}/rolling_state.json', 'w'))
                json.dump(dict(trn=TRN, stop_iteration=cand, confirmed_at=done, tol=tol, planned=TOTAL), open(f'{OUT}/converged.json', 'w'), indent=1)
                open(f'{OUT}/total.txt', 'w').write(str(cand))
                for d in glob.glob(f'{OUT}/ck_[0-9]*'): shutil.rmtree(d, ignore_errors=True)
                print('CF_CONVERGED', TRN, 'iteration', cand, 'confirmed at', done, flush=True); break
            shutil.rmtree(ck, ignore_errors=True); shutil.copytree(f'{OUT}/ck_{done}', ck); json.dump({'done': done}, open(f'{OUT}/rolling_state.json', 'w'))
        else:
            shutil.rmtree(ck, ignore_errors=True); os.rename(tmp, ck); json.dump({'done': done}, open(f'{OUT}/rolling_state.json', 'w'))
    print('CF_TRAIN_DONE', TRN, done, flush=True)
else:
    os.makedirs(f'{B}/predictions_v3', exist_ok=True); os.makedirs(f'{B}/models/manifests', exist_ok=True)
    cf = cellflow.model.CellFlow.load(glob.glob(f'{OUT}/rolling/*.pkl')[0]); items, r = test_items(); lines = []
    for x in r.itertuples():
        Y = predict(cf, x.source, x.ko, int(x.hpf), int(x.source_hpf)); assert np.isfinite(Y).all()
        short = x.test.split('_')[0] + x.test.split('_')[1].replace('x', ''); st = x.source.replace('@', '').replace('~', 'p').replace('+', '')
        tag = f'zm_{short}_{st}_cellflow{SSUF}'; np.save(f'{B}/predictions_v3/pred_{tag}_{x.target}_unknown.npy' if not TEST else f'{OUT}/pred_{tag}_{x.target}.npy', Y); lines.append(f'{tag}|{x.target}|{x.source}')
    tests = sorted(set(r.test))
    for t in tests: open(f'{B}/models/manifests/{t}__cellflow{SSUF}.txt' if not TEST else f'{OUT}/manifest_{t}.txt', 'w').write('\n'.join(l for l in lines if l.split('|')[0].startswith('zm_' + t.split('_')[0] + t.split('_')[1].replace('x', ''))) + '\n')
    print('CF_PREDICT_DONE', TRN, len(lines))
