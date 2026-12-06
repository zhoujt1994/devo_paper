"""Scorer of Tasks 1 and 2: generated cells of one held-out stage against the real cells (step 3 of methods/2_06_expression_change_scores.md).

For every (model, target stage) with a prediction file pred_<model>_<target>_<cond_mode>.npy:
  1. A cell type is assigned to every generated cell: the cells are projected through the scaler and the PCA of the real
     cells of the target stage (significant components) and take the majority label of their 15 nearest real cells
     (build_ct_pca_cache.py; if a stage has no such reference, nearest neighbours in the 1,925-gene space are used). The
     labels are stored in the label cache, which Tasks 5 and 6 read.
  2. Cell types with at least MIN_CELLS (30) real cells at the target stage are scored. One row is written per
     (model, target, cell type), with n_gen (generated cells of the type, may be 0; a type without generated cells has a
     zero profile). The consumer applies the threshold on n_gen.
  3. Columns:
       pearson, cosine_sim, r2      generated against real mean profile of the cell type (all genes)
       delta_pearson, fc_pearson    Pearson r of (target - source) and of log2((target + 0.01) / (source + 0.01)) over the
                                    50 temporal genes of the stage pair; source = real mean profile of the cell type at
                                    the source stage; needs >= 30 real source cells of the type (n_real_src)
       *_gensrc                     the same with the generated change measured against the model's own prediction of the
                                    source stage (present when a file pred_<model>_<source>_... exists, that is for rollout
                                    predictions); needs >= 30 generated source cells of the type (n_gen_src)
       *_ctdeg                      the same over temporal genes ranked within the cell type
       *_pop, *_pop_gensrc          the same on the mean over all cells (no cell types)
       deg_auroc, deg_aupr          recovery of the 100 genes with the largest real change by |generated change|
       marker_gene_corr, marker_ct_corr   correlation over the (cell type x marker gene) matrix, per gene and per cell type
       proportion_corr              Pearson r of cell-type proportions, real against generated
       ct_coverage, ct_coverage_ratio, ct_separation, ct_separation_ratio   number of cell types with >= 30 generated cells
                                    (ratio: divided by the number of real cell types) and between/within cell-type variance
Generated expression is used as written by the model, without a floor at zero (the original runs set DEVO_NO_CLIP_GEN=1).
--species organoid is the entry of the organoid benchmark (step 2 of
methods/3_04_organoid_benchmark_scores_and_composition.md): the real cells of a
study-day are read through organoid_common.py of that group; nothing else differs from the mouse and zebrafish paths.

Inputs:  --predictions_dir (eval_paths.PRED_ALL); processed atlas of the target and source stage (eval_paths.ATLAS);
         eval_paths.DEGS, DEGS_PERCT (compute_ranksum_degs.py; if a pair has no file, the temporal genes are computed here);
         eval_paths.CT_PCA_CACHE (build_ct_pca_cache.py).
Outputs: --out_csv; label files in eval_paths.CT_LABEL_CACHE.

    python analyze_comprehensive.py --predictions_dir <PRED_ALL> --models v2u_hoct_symdrop_latae200r5_s42 \
        --species mouse --pair E8.25:E8.0 --cond_mode unknown --out_csv out.csv
"""
import os
import sys
import pickle
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr, ranksums

from scipy.spatial.distance import cosine
from sklearn.metrics import r2_score, roc_auc_score, average_precision_score

def _fc(num, den, eps=0.01):
    """log2 fold change of num against den on a gene subset; negative values are set to 0 before the logarithm."""
    return np.log2(np.clip(num, 0, None) + eps) - np.log2(np.clip(den, 0, None) + eps)


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
import eval_paths as P  # noqa: E402
from stages import get_pairs  # noqa: E402

INDIR = str(P.ATLAS) + '/'
MIN_CELLS = 30
# Gates of the per-cell-type change values on the number of source cells (see row_for_ct); set by --min_real_src and
# --min_gen_src. Every current table uses MIN_CELLS for both.
REAL_SRC_MIN = MIN_CELLS
GEN_SRC_MIN = MIN_CELLS
TOP_DEGS = 50
TOP_MARKERS = 30
VAR_CAP = 8000   # subsample cap for the CT variance decomposition (diversity metrics)
DEG_LABEL_TOPK = 100  # # of real DEGs treated as positive labels for AUROC/AUPR


def load_real(stage, species='mouse'):
    """Real expression, cell-type labels (lower case) and gene names of one stage of `species`."""
    if species == 'mouse':
        p = f'{INDIR}mouse_data/seurat_object_{stage}_processed.h5ad'
        a = ad.read_h5ad(p, 'r').to_memory()
        ctcol = 'cell_type'
    elif species == 'zebrafish':
        p = f'{INDIR}zebrafish_data/seurat_object_{stage}_processed.h5ad'
        a = ad.read_h5ad(p, 'r').to_memory()
        ctcol = 'cell_type'
    elif species == 'organoid':
        # Organoid benchmark (pipeline/organoid_disease/; step 2 of methods/3_04_organoid_benchmark_scores_and_composition.md). `stage` is "<study>_d<day>", for example "brain_tre_d30".
        # The study filter, the day column and the subset to the 1,925 genes are defined in organoid_common.py of that
        # group; every metric is the one of this file. DEVO_ORG_REAL_BASIS selects the cells of the real reference
        # (default and value of the paper: all cells of the study-day).
        _OM = str(Path(__file__).resolve().parents[3] / "organoid_disease" / "modules")
        if _OM not in sys.path:
            sys.path.insert(0, _OM)
        import organoid_common as _OC
        _study, _d = stage.rsplit('_d', 1)
        _cfg = dict(_OC.ORGANOID_CONFIG[_study])
        _cfg['split_key'] = os.environ.get('DEVO_ORG_REAL_BASIS', 'all')
        _a = _OC.load_organoid_adata(_cfg)
        _genes = [str(g) for g in np.load(_OC.GENE_LIST_PATH, allow_pickle=True)]
        _X, _ct = _OC.load_stage_matrix(_a, int(_d), gene_list=_genes)
        return (np.asarray(_X, dtype=np.float32),
                np.asarray([str(c).lower() for c in _ct]),
                np.asarray(_genes))
    else:
        raise ValueError(f"unknown species: {species}")
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.array(a.X)
    X = np.asarray(X, dtype=np.float32)
    ct = a.obs[ctcol].astype(str).str.lower().values
    var_names = a.var_names.values
    return X, ct, var_names


def knn_ct_assign(pred, real_X, real_ct, k=15):
    nn = NearestNeighbors(n_neighbors=k).fit(real_X)
    idx = nn.kneighbors(pred, return_distance=False)
    out = np.empty(pred.shape[0], dtype=object)
    for i in range(pred.shape[0]):
        v, c = np.unique(real_ct[idx[i]], return_counts=True)
        out[i] = v[c.argmax()]
    return out


# --- Assignment in PCA space (--assign_space pca): generated cells are projected through the stored scaler and PCA of
# the real cells and the stored pynndescent index is queried. The stores are written by build_ct_pca_cache.py. ---
_PCA_CACHE = {}
import ct_label_cache as _CTL


def load_pca_cache(cache_dir, species, stage):
    key = (species, stage)
    if key not in _PCA_CACHE:
        import joblib
        p = f'{cache_dir}/{species}_{stage}.joblib'
        _PCA_CACHE[key] = joblib.load(p) if os.path.exists(p) else None
        if _PCA_CACHE[key] is None:
            print(f'  WARN: no PCA cache {p} -> falling back to raw-space KNN', flush=True)
    return _PCA_CACHE[key]

def knn_ct_assign_cached(gen_X, cache, k=15):
    """Project generated cells through the stored scaler and PCA and query the stored index.
    A prediction whose largest value exceeds 20 is treated as counts and converted first:
    negative values set to 0, scaled to 10,000 per cell, log1p."""
    g = np.asarray(gen_X, dtype=np.float32)
    if float(g.max()) > 20.0:   # count space (log-normalized values reach about 9 to 12)
        g = np.clip(g, 0, None)
        tot = g.sum(axis=1, keepdims=True); tot[tot == 0] = 1.0
        g = np.log1p(g / tot * 1e4)
    pc = cache['pca'].transform(cache['scaler'].transform(g))[:, :cache['n_sig']]
    pc = np.ascontiguousarray(pc.astype(np.float32))
    idx, _ = cache['knn'].query(pc, k=k)          # pynndescent approximate KNN
    real_ct = np.asarray(cache['real_ct'])
    out = np.empty(pc.shape[0], dtype=object)
    for i in range(pc.shape[0]):
        v, c = np.unique(real_ct[idx[i]], return_counts=True)
        out[i] = v[c.argmax()]
    return out


def pseudobulk(X, ct, cts):
    out = {}
    for c in cts:
        m = ct == c
        if m.sum() == 0:
            continue
        out[c] = X[m].mean(axis=0)
    return out


def ct_diversity_full(X, lab, rng=None):
    """as ct_diversity, plus the TOTAL number of types present (no MIN_CELLS cut)."""
    cov, sep = ct_diversity(X, lab, rng=rng)
    return cov, sep, len({c for c in np.asarray(lab).tolist()})


def ct_diversity(X, lab, rng=None):
    """Generation-diversity decomposition of a cell cloud grouped by CT label.

    Returns (coverage, separation):
      coverage   = # CTs with >= MIN_CELLS cells (how many CTs the cloud spans)
      separation = between-CT variance / within-CT variance (scale-invariant;
                   centroid spread relative to intra-CT spread). NaN if <2 CTs.
    Subsamples to VAR_CAP for the separation calc; coverage uses full counts.
    """
    lab = np.asarray(lab)
    lab_all = [c for c in set(lab.tolist())]
    cts = [c for c in lab_all if (lab == c).sum() >= MIN_CELLS]
    coverage = len(cts)
    n_types_all = len(lab_all)          # every type present, no MIN_CELLS cut
    if coverage < 2:
        return coverage, float('nan')
    if len(X) > VAR_CAP:
        rng = rng or np.random.default_rng(0)
        sub = rng.choice(len(X), VAR_CAP, replace=False)
        Xs, ls = X[sub], lab[sub]
    else:
        Xs, ls = X, lab
    cts_s = [c for c in cts if (ls == c).sum() >= MIN_CELLS]
    if len(cts_s) < 2:
        return coverage, float('nan')
    mask = np.isin(ls, cts_s)
    Xu, lu = Xs[mask], ls[mask]
    N = len(Xu)
    gmean = Xu.mean(0)
    between = within = 0.0
    for c in cts_s:
        m = lu == c
        w = m.sum() / N
        cen = Xu[m].mean(0)
        between += w * float(((cen - gmean) ** 2).sum())
        within += w * float(((Xu[m] - cen) ** 2).sum(1).mean())
    sep = between / within if within > 0 else float('nan')
    return coverage, sep


def top_temporal_degs(source_X, target_X, ntop=TOP_DEGS):
    """Rank genes by |ranksum stat| across cells (two-sided, per gene)."""
    G = source_X.shape[1]
    stats = np.zeros(G, dtype=np.float64)
    for g in range(G):
        sv, tv = source_X[:, g], target_X[:, g]
        # ranksums returns nan if either side is all-constant at the same value.
        try:
            stats[g] = ranksums(tv, sv).statistic
        except Exception:
            stats[g] = 0.0
    stats = np.nan_to_num(stats, nan=0.0)
    return np.argsort(-np.abs(stats))[:ntop]


def load_cached_degs(source, target, ntop=TOP_DEGS, cache_dir=None):
    """Indices of the top-ntop temporal genes of a stage pair (compute_ranksum_degs.py). None if there is no file."""
    if cache_dir is None:
        cache_dir = str(P.DEGS)
    # Prefer .npz (has full stats → can re-truncate to different ntop).
    npz_p = f'{cache_dir}/{source}_{target}.npz'
    if os.path.exists(npz_p):
        z = np.load(npz_p)
        stats = z['stats']
        return np.argsort(-np.abs(stats))[:ntop]
    npy_p = f'{cache_dir}/{source}_{target}.npy'
    if os.path.exists(npy_p):
        top = np.load(npy_p)
        return top[:ntop]
    return None


def load_cached_degs_perct(source, target, ntop=TOP_DEGS, cache_dir=None):
    """Load per-CT DEGs for a pair (pkl written by compute_ranksum_degs --mode perct).
    Returns {ct_lower: top_idx_array}. Empty dict if missing."""
    if cache_dir is None:
        cache_dir = str(P.DEGS_PERCT)
    p = f'{cache_dir}/{source}_{target}.pkl'
    if not os.path.exists(p):
        return {}
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    out = {}
    for ct, payload in raw.items():
        stats = payload['stats']
        out[ct] = np.argsort(-np.abs(stats))[:ntop]
    return out


def top_markers(real_X, real_ct, valid_cts, ntop=TOP_MARKERS):
    """Per-CT vs rest: gene with largest log-fold-change mean diff. Union the
    top-k per CT and return as a sorted unique list of gene indices."""
    markers = set()
    for c in valid_cts:
        m = real_ct == c
        other = ~m
        if m.sum() < 5 or other.sum() < 5:
            continue
        diff = real_X[m].mean(0) - real_X[other].mean(0)
        top = np.argsort(-diff)[:ntop]
        markers.update(top.tolist())
    return sorted(markers)


def row_for_ct(model, target, source, ct, pb_gen, pb_real, pb_cond, pb_gen_src,
               degs, n_gen, n_real, degs_ct=None, n_gen_src=None, n_real_src=None):
    """Compute per-CT metrics.

    pb_cond    : real-source pseudobulk (used for delta/fc/AUROC; baseline).
    pb_gen_src : generated-source pseudobulk, when available (used for the
                 gen-source variants of delta/fc). None for the first pair in
                 the trajectory (no earlier prediction).
    """
    g = pb_gen[ct]
    t = pb_real[ct]
    row = {
        'model': model, 'target': target, 'source': source, 'cell_type': ct,
        'n_gen': int(n_gen), 'n_real': int(n_real),
        'pearson': float(pearsonr(g, t)[0]),
        'cosine_sim': float(1.0 - cosine(g, t)),
        'r2': float(r2_score(t, g)),
    }
    eps = 0.01
    # --- Metrics vs real source (baseline) -------------------------------
    # Real-source gate: the per-cell-type change values use the real source profile of this cell type, so they need
    # at least REAL_SRC_MIN (30) real source cells of it. n_real_src is written into the row.
    _rs_min = REAL_SRC_MIN
    if n_real_src is not None:
        row['n_real_src'] = int(n_real_src)
    _real_ok = n_real_src is None or n_real_src >= _rs_min
    if ct in pb_cond and len(degs) >= 10 and _real_ok:
        c = pb_cond[ct]
        dg, dr = g[degs] - c[degs], t[degs] - c[degs]
        row['delta_pearson'] = float(pearsonr(dg, dr)[0])
        fg, fr = _fc(g[degs], c[degs], eps), _fc(t[degs], c[degs], eps)
        row['fc_pearson'] = float(pearsonr(fg, fr)[0])
        # DEG identification: labels = top-K real DEGs by |t-c|; scores = |g-c|.
        abs_real = np.abs(t - c)
        labels = np.zeros_like(t, dtype=np.int8)
        topk = min(DEG_LABEL_TOPK, len(t))
        labels[np.argsort(abs_real)[-topk:]] = 1
        scores = np.abs(g - c)
        if labels.sum() > 0 and labels.sum() < len(labels):
            row['deg_auroc'] = float(roc_auc_score(labels, scores))
            row['deg_aupr']  = float(average_precision_score(labels, scores))
        else:
            row['deg_auroc'] = float('nan')
            row['deg_aupr']  = float('nan')
    else:
        row['delta_pearson'] = float('nan')
        row['fc_pearson'] = float('nan')
        row['deg_auroc'] = float('nan')
        row['deg_aupr'] = float('nan')
    # --- Gen-source variants: replace pb_cond with pb_gen_src ------------
    # Generated-source gate: pb_gen_src is zero for a cell type that the generated source does not contain, so a
    # per-cell-type gensrc value needs at least MIN_CELLS generated source cells of that type. n_gen_src is written into
    # the row.
    _gs_min = GEN_SRC_MIN
    if n_gen_src is not None:
        row['n_gen_src'] = int(n_gen_src)
    if (pb_gen_src is not None and ct in pb_gen_src and ct in pb_cond and len(degs) >= 10
            and (n_gen_src is None or n_gen_src >= _gs_min)):
        c_real = pb_cond[ct]
        c_gs   = pb_gen_src[ct]
        dg_gs = g[degs] - c_gs[degs]
        dr    = t[degs] - c_real[degs]   # real delta unchanged
        # A prediction identical to its own generated source (the copy floor of the rollout) gives a flat dg_gs and
        # an undefined Pearson r; this case is reported as 0. Every other undefined value stays NaN.
        _flat_gs = float(np.abs(dg_gs).max()) < 1e-12
        row['delta_pearson_gensrc'] = 0.0 if _flat_gs else float(pearsonr(dg_gs, dr)[0])
        fg_gs = _fc(g[degs], c_gs[degs], eps)
        fr    = _fc(t[degs], c_real[degs], eps)
        row['fc_pearson_gensrc'] = 0.0 if _flat_gs else float(pearsonr(fg_gs, fr)[0])
    else:
        row['delta_pearson_gensrc'] = float('nan')
        row['fc_pearson_gensrc'] = float('nan')
    # --- Per-CT DEG variants: DEGs ranked within THIS CT's cells --------
    if degs_ct is not None and ct in pb_cond and len(degs_ct) >= 10 and _real_ok:
        c = pb_cond[ct]
        dg, dr = g[degs_ct] - c[degs_ct], t[degs_ct] - c[degs_ct]
        row['delta_pearson_ctdeg'] = float(pearsonr(dg, dr)[0])
        fg = _fc(g[degs_ct], c[degs_ct], eps)
        fr = _fc(t[degs_ct], c[degs_ct], eps)
        row['fc_pearson_ctdeg'] = float(pearsonr(fg, fr)[0])
    else:
        row['delta_pearson_ctdeg'] = float('nan')
        row['fc_pearson_ctdeg'] = float('nan')
    return row


_n_seen = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions_dir', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--species', default='mouse', choices=['mouse', 'zebrafish', 'organoid'],
                    help='Atlas of the real cells and stage pairs. organoid: used by pipeline/organoid_disease/ with '
                         '--pair <study>_d<target>:<study>_d<source>.')
    ap.add_argument('--stage_set', default='all', choices=['seen', 'heldout', 'all'])
    ap.add_argument('--pair', default='',
                    help='Run only this "target:source" pair (overrides stage_set).')
    ap.add_argument('--cond_mode', default='unknown', choices=['unknown', 'known', 'srcct'])
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--assign_space', default='pca', choices=['raw', 'pca'],
                    help="Space of the cell-type assignment. 'pca' (used for every table) = scaler, PCA, "
                         "significant components and the stored neighbour index of the real cells. "
                         "'raw' = nearest neighbours in the 1,925-gene space.")
    ap.add_argument('--pca_cache_dir', default=str(P.CT_PCA_CACHE),
                    help='Per-stage joblib files {scaler, pca, n_sig, knn, real_ct} of build_ct_pca_cache.py.')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--min_real_src', type=int, default=MIN_CELLS,
                    help='Real source cells of a cell type needed for its change values (default 30). The rows scored '
                         'before this gate existed are reproduced with 1.')
    ap.add_argument('--min_gen_src', type=int, default=MIN_CELLS,
                    help='Generated source cells of a cell type needed for its *_gensrc values (default 30). The rows '
                         'scored before this gate existed are reproduced with 0.')
    args = ap.parse_args()
    global REAL_SRC_MIN, GEN_SRC_MIN
    REAL_SRC_MIN, GEN_SRC_MIN = args.min_real_src, args.min_gen_src

    models = [m.strip() for m in args.models.split(',') if m.strip()]
    if args.pair:
        t, s = args.pair.split(':')
        pairs = [(t.strip(), s.strip())]
    else:
        pairs = get_pairs(args.stage_set, args.species)

    real_cache = {}  # stage -> (X, ct, var_names)
    all_rows = []
    for target, source in pairs:
        print(f'=== {target} <- {source} ===', flush=True)
        if target not in real_cache:
            real_cache[target] = load_real(target, args.species)
        if source not in real_cache:
            real_cache[source] = load_real(source, args.species)
        true_X, true_ct, gene_index = real_cache[target]
        cond_X, cond_ct, _ = real_cache[source]
        degs = load_cached_degs(source, target)
        if degs is None:
            print(f'  DEG cache miss; computing ranksum ({cond_X.shape[0]}+{true_X.shape[0]} cells)', flush=True)
            degs = top_temporal_degs(cond_X, true_X)
        else:
            print(f'  DEGs (cached): top5={degs[:5].tolist()}', flush=True)
        degs_ct_map = load_cached_degs_perct(source, target)
        if degs_ct_map:
            print(f'  per-CT DEGs (cached): {len(degs_ct_map)} CTs', flush=True)

        # Load all gen preds for this target AND (if present) this source.
        # The source prediction comes from a prior (source, source's-source)
        # pair; same filename convention, just using `source` as target stage.
        gen_data = {}
        for model in models:
            p = f'{args.predictions_dir}/pred_{model}_{target}_{args.cond_mode}.npy'
            if not os.path.exists(p):
                continue
            X_gen = np.load(p)
            if X_gen.shape[1] != true_X.shape[1]:
                print(f'  shape mismatch {model}: {X_gen.shape} vs {true_X.shape}, skip')
                continue
            # The number of cells of every prediction is recorded; a warning is printed at the end when the models
            # of one target were scored on different numbers of cells (fewer cells lower the correlations).
            _n_seen.setdefault(target, {})[model] = int(X_gen.shape[0])
            # The assigned labels are stored on disk (ct_label_cache.py); the transition maps of Tasks 5 and 6
            # read the same labels.
            if args.assign_space == 'pca' and (_tc := load_pca_cache(args.pca_cache_dir, args.species, target)) is not None:
                gen_ct = _CTL.get_or_compute(p, args.species, model,
                                             lambda: knn_ct_assign_cached(X_gen, _tc, k=args.k))
            else:
                gen_ct = knn_ct_assign(X_gen, true_X, true_ct, k=args.k)
            # Optional: gen-source pred. Absent for the first pair in a chain
            # (e.g. source=E3.5 has no earlier gen prediction).
            p_src = f'{args.predictions_dir}/pred_{model}_{source}_{args.cond_mode}.npy'
            gen_src_X = gen_src_ct = None
            if os.path.exists(p_src):
                X_src = np.load(p_src)
                if X_src.shape[1] == cond_X.shape[1]:
                    gen_src_X = X_src
                    if args.assign_space == 'pca' and (_sc := load_pca_cache(args.pca_cache_dir, args.species, source)) is not None:
                        gen_src_ct = _CTL.get_or_compute(p_src, args.species, model,
                                                         lambda: knn_ct_assign_cached(gen_src_X, _sc, k=args.k))
                    else:
                        gen_src_ct = knn_ct_assign(gen_src_X, cond_X, cond_ct, k=args.k)
            gen_data[model] = (X_gen, gen_ct, gen_src_X, gen_src_ct)
        if not gen_data:
            continue

        # Scored cell types: at least MIN_CELLS real cells at the target stage. The generated side is not gated
        # here: a row is written for every such type with n_gen, and the consumer applies its threshold on n_gen.
        real_cts = sorted(set(true_ct))
        valid_cts = [c for c in real_cts if (true_ct == c).sum() >= MIN_CELLS]
        if not valid_cts:
            print(f'  no valid CTs at threshold {MIN_CELLS}; skip')
            continue

        marker_idx = top_markers(true_X, true_ct, valid_cts)
        pb_true = pseudobulk(true_X, true_ct, valid_cts)
        pb_cond = pseudobulk(cond_X, cond_ct, valid_cts)

        # --- M2: whole-population pseudobulks (no CT grouping) -------------
        pop_true = true_X.mean(axis=0)
        pop_cond = cond_X.mean(axis=0)

        # --- Generation-diversity reference (real upper bound for this stage)
        _vd_rng = np.random.default_rng(0)
        real_cov, real_sep = ct_diversity(true_X, true_ct, rng=_vd_rng)
        # Denominator of ct_coverage_ratio: every real cell type of the stage, without the MIN_CELLS filter, so that the
        # ratio is the fraction of real cell types that the prediction populates and cannot exceed 1.
        _, _, real_n_types = ct_diversity_full(true_X, true_ct, rng=_vd_rng)

        G = true_X.shape[1]
        for model, (X_gen, gen_ct, gen_src_X, gen_src_ct) in gen_data.items():
            pb_gen_raw = pseudobulk(X_gen, gen_ct, valid_cts)
            pb_gen_src_raw = (pseudobulk(gen_src_X, gen_src_ct, valid_cts)
                              if gen_src_X is not None else None)
            # Zero-fill missing CTs so every model is scored over the SAME
            # valid_cts set (fair across-model comparison).
            pb_gen = {c: pb_gen_raw.get(c, np.zeros(G, dtype=np.float32))
                      for c in valid_cts}
            pb_gen_src = None if pb_gen_src_raw is None else {
                c: pb_gen_src_raw.get(c, np.zeros(G, dtype=np.float32))
                for c in valid_cts
            }
            model_rows = []
            for c in valid_cts:
                if c not in pb_true:
                    continue
                n_gen = int((gen_ct == c).sum())
                n_real = int((true_ct == c).sum())
                n_gen_src = int((gen_src_ct == c).sum()) if gen_src_ct is not None else None
                r = row_for_ct(model, target, source, c, pb_gen, pb_true, pb_cond,
                               pb_gen_src, degs, n_gen, n_real,
                               degs_ct=degs_ct_map.get(c), n_gen_src=n_gen_src,
                               n_real_src=int((cond_ct == c).sum()))
                model_rows.append(r)
            if not model_rows:
                continue

            # --- M2: whole-population delta/fc across DEGs ----------------
            pop_gen = X_gen.mean(axis=0)
            pop_gen_src = (gen_src_X.mean(axis=0)
                           if gen_src_X is not None else None)
            eps = 0.01
            if len(degs) >= 10:
                dg = pop_gen[degs] - pop_cond[degs]
                dr = pop_true[degs] - pop_cond[degs]
                delta_p_pop = float(pearsonr(dg, dr)[0])
                fg = _fc(pop_gen[degs], pop_cond[degs], eps)
                fr = _fc(pop_true[degs], pop_cond[degs], eps)
                fc_p_pop = float(pearsonr(fg, fr)[0])
            else:
                delta_p_pop = float('nan')
                fc_p_pop = float('nan')
            if pop_gen_src is not None and len(degs) >= 10:
                dg_gs = pop_gen[degs] - pop_gen_src[degs]
                dr    = pop_true[degs] - pop_cond[degs]
                # flat dg_gs (prediction identical to its own generated source): reported as 0, as for the
                # per-cell-type gensrc values above.
                _flat_pop = float(np.abs(dg_gs).max()) < 1e-12
                delta_p_pop_gensrc = 0.0 if _flat_pop else float(pearsonr(dg_gs, dr)[0])
                fg_gs = _fc(pop_gen[degs], pop_gen_src[degs], eps)
                fr    = _fc(pop_true[degs], pop_cond[degs], eps)
                fc_p_pop_gensrc = 0.0 if _flat_pop else float(pearsonr(fg_gs, fr)[0])
            else:
                delta_p_pop_gensrc = float('nan')
                fc_p_pop_gensrc = float('nan')
            for r in model_rows:
                r['delta_pearson_pop'] = delta_p_pop
                r['fc_pearson_pop'] = fc_p_pop
                r['delta_pearson_pop_gensrc'] = delta_p_pop_gensrc
                r['fc_pearson_pop_gensrc'] = fc_p_pop_gensrc

            # Marker correlations across CTs; same CT set (valid_cts) for every
            # model; missing-gen CTs contribute zero-vectors. Fair across models.
            if len(marker_idx) >= 5 and len(valid_cts) >= 2:
                cts_both = [c for c in valid_cts if c in pb_true]
                pb_real_m = pd.DataFrame({c: pb_true[c][marker_idx] for c in cts_both}).T
                pb_gen_m = pd.DataFrame({c: pb_gen[c][marker_idx] for c in cts_both}).T
                try:
                    gene_corr = float(pb_real_m.corrwith(pb_gen_m, axis=0).mean())
                    ct_corr = float(pb_real_m.T.corrwith(pb_gen_m.T, axis=0).mean())
                except Exception:
                    gene_corr, ct_corr = float('nan'), float('nan')
            else:
                gene_corr, ct_corr = float('nan'), float('nan')
            for r in model_rows:
                r['marker_gene_corr'] = gene_corr
                r['marker_ct_corr'] = ct_corr

            # Proportion correlation across ALL real CTs.
            prop_real = np.array([(true_ct == c).sum() / len(true_ct) for c in real_cts])
            prop_gen = np.array([(gen_ct == c).sum() / len(gen_ct) for c in real_cts])
            prop_corr = float(pearsonr(prop_real, prop_gen)[0]) if len(real_cts) >= 3 else float('nan')
            for r in model_rows:
                r['proportion_corr'] = prop_corr

            # Diversity of the generated cells: number of cell types and their separation, against the real cells.
            gen_cov, gen_sep = ct_diversity(X_gen, gen_ct, rng=np.random.default_rng(0))
            ct_cov_ratio = gen_cov / real_n_types if real_n_types else float('nan')
            ct_sep_ratio = gen_sep / real_sep if (real_sep and np.isfinite(real_sep)) else float('nan')
            for r in model_rows:
                r['ct_coverage'] = gen_cov
                r['ct_coverage_ratio'] = ct_cov_ratio
                r['ct_separation'] = gen_sep
                r['ct_separation_ratio'] = ct_sep_ratio

            all_rows.extend(model_rows)

            print(f'  {model:28s} valid_cts={len(valid_cts)} '
                  f'mean_pearson={np.nanmean([r["pearson"] for r in model_rows]):.3f} '
                  f'delta_p={np.nanmean([r["delta_pearson"] for r in model_rows]):.3f} '
                  f'marker_gene={gene_corr:.3f} prop={prop_corr:.3f} '
                  f'ct_cov={gen_cov}/{real_cov} ct_sep_r={ct_sep_ratio:.2f}')

    df = pd.DataFrame(all_rows)
    # report every target at which the models were scored on different numbers of cells
    for _t, _d in sorted(_n_seen.items()):
        if len(set(_d.values())) > 1:
            print(f'  WARNING unequal n at {_t}: {_d} -- correlation metrics\n                  are attenuated at smaller n; do not compare these directly')

    df.to_csv(args.out_csv, index=False)
    print(f'\nWrote {args.out_csv} ({len(df)} rows)')
    if len(df) > 0:
        cols = ['pearson', 'cosine_sim', 'r2', 'delta_pearson', 'fc_pearson',
                'delta_pearson_gensrc', 'fc_pearson_gensrc',
                'delta_pearson_pop', 'fc_pearson_pop',
                'delta_pearson_pop_gensrc', 'fc_pearson_pop_gensrc',
                'delta_pearson_ctdeg', 'fc_pearson_ctdeg',
                'deg_auroc', 'deg_aupr',
                'marker_gene_corr', 'marker_ct_corr', 'proportion_corr',
                'ct_coverage', 'ct_coverage_ratio', 'ct_separation', 'ct_separation_ratio']
        cols = [c for c in cols if c in df.columns]
        summary = df.groupby('model')[cols].mean().round(3)
        print('\n=== Mean per model (across all stages+CTs) ===')
        print(summary.to_string())


if __name__ == '__main__':
    main()
