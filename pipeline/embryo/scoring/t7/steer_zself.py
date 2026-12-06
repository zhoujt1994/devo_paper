"""Assignment of forced-fate cells to fates with the generated side standardised by its own statistics (module; Task 7).

Used by score_fidelity.py (multi-way landed accuracy, marker correlation across cell types), score_ladder.py (pairwise two-way
accuracy) and by the scorer of the text generators (pipeline/embryo/scoring/cache/), steps 5 and 6 of methods/2_17_steering.md,
so that every Task 7 number uses one definition.

Every Task 7 scorer assigns a generated cell to a fate by comparison with the REAL fate centroids in a z-space across fates,
built on a marker gene set:

    mu, sd = CM.mean(0), CM.std(0)          # CM = (fates, markers) real centroids
    landed = argmax_f  cos( z(gen), z(real_centroid_f) )

In the plain version both sides are standardised with the real statistics. The generated cells of all forced fates lie in one
region of expression space, compressed toward a shared offset, so division by the real spread across fates leaves them near one
centroid. In the self-standardised version the generated side is standardised by its OWN mean and s.d. across fates, computed
once per (model, source) over all forced fates and shared by all of them:

  * the transform is shared across fates, so it carries no information about the fate that a cell was forced to;
  * the axis still comes from the real standardised centroids, so the direction is defined by the real cells.

Inputs: arrays passed by the caller (real centroids, real cells, generated cells). Outputs: return values only.
"""
import numpy as np


def marker_index(cent, targets, rX, rct, k=20):
    """Union of the top-k genes UP in each target relative to the other targets' REAL CELLS.

    The background is the cell-weighted mean over the other targets, not the mean of their
    centroids (the same rule as in score_fidelity.py and score_steer_split.py).

    `cent` maps fate -> full centroid; `rX`/`rct` are the real matrix and lowercase labels.
    """
    tl = [t.lower() for t in targets]
    pmask = np.isin(rct, tl)
    idx = []
    for f in targets:
        bg = rX[pmask & (rct != f.lower())].mean(0)
        idx += list(np.argsort(cent[f] - bg)[::-1][:k])
    return np.array(sorted(set(idx)))


def _znorm(M, mu, sd):
    """across-fate standardise then L2-normalise rows, so argmax of the dot IS nearest by cosine."""
    Z = (M - mu) / sd
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


def landed_zself(cent, targets, gidx, gen_by_fate):
    """Multi-way landed accuracy with the generated side self-standardised.

    cent          fate -> full centroid (real)
    targets       fate order; the classifier's label set
    gidx          marker gene indices (from marker_index)
    gen_by_fate   fate -> generated cell matrix (n, n_genes_full); fates may be missing

    Returns (acc_by_fate, confusion) where confusion[i, j] is the fraction of cells forced to
    targets[i] that land on targets[j]. Uses ONE shared (mu, sd) over all present fates.
    """
    CM = np.stack([cent[f][gidx] for f in targets])                 # (F, G) real centroids
    rmu, rsd = CM.mean(0), CM.std(0) + 1e-8
    CZ = _znorm(CM, rmu, rsd)

    present = [f for f in targets if gen_by_fate.get(f) is not None]
    if not present:
        return {}, np.full((len(targets), len(targets)), np.nan)
    # the SHARED generated transform: across-fate statistics of the per-fate MEANS, so it carries
    # no information about which fate any individual cell was told to become.
    GM = np.stack([np.asarray(gen_by_fate[f])[:, gidx].mean(0) for f in present])
    gmu, gsd = GM.mean(0), GM.std(0) + 1e-8

    conf = np.full((len(targets), len(targets)), np.nan)
    acc = {}
    for i, f in enumerate(targets):
        P = gen_by_fate.get(f)
        if P is None:
            continue
        a = (_znorm(np.asarray(P)[:, gidx], gmu, gsd) @ CZ.T).argmax(1)
        for j in range(len(targets)):
            conf[i, j] = (a == j).mean()
        acc[f] = float(conf[i, i])
    return acc, conf


def landed_ceiling(cent, targets, gidx, real_by_fate):
    """Real cells scored by the same rule -- real standardised by REAL across-fate statistics.

    This is the ceiling against which the self-standardised number is read (the real side uses its own statistics in both
    versions, so both columns share one ceiling).
    """
    CM = np.stack([cent[f][gidx] for f in targets])
    CZ = _znorm(CM, CM.mean(0), CM.std(0) + 1e-8)
    out = {}
    for i, f in enumerate(targets):
        R = real_by_fate.get(f)
        if R is None:
            continue
        a = (_znorm(np.asarray(R)[:, gidx], CM.mean(0), CM.std(0) + 1e-8) @ CZ.T).argmax(1)
        out[f] = float((a == i).mean())
    return out


def two_way_zself(cent, targets, gidx, gen_by_fate, real_by_fate, a, b, k=30):
    """Pairwise two-way accuracy in the self-standardised marker z-space.

    Same computation as `landing_zmk` of score_steer_split.py: real centroids
    z-scored across fates, generated cells z-scored by the generated across-fate statistics, the
    discriminating direction taken as the top-k genes separating a and b IN THAT Z SPACE.

    Returns (acc, ceiling). Chance is 0.5.
    """
    present = [f for f in targets if gen_by_fate.get(f) is not None]
    if gen_by_fate.get(a) is None or gen_by_fate.get(b) is None:
        return np.nan, np.nan
    Rm = np.stack([cent[f][gidx] for f in targets], 1)              # (G, F)
    Gm = np.stack([np.asarray(gen_by_fate[f])[:, gidx].mean(0) for f in present], 1)
    rmu, rsd = Rm.mean(1, keepdims=True), Rm.std(1, keepdims=True) + 1e-8
    gmu, gsd = Gm.mean(1, keepdims=True), Gm.std(1, keepdims=True) + 1e-8
    RZ = (Rm - rmu) / rsd
    ia, ib = targets.index(a), targets.index(b)
    gk = np.argsort(np.abs(RZ[:, ia] - RZ[:, ib]))[::-1][:k]
    mid, dirn = 0.5 * (RZ[gk, ia] + RZ[gk, ib]), (RZ[gk, ia] - RZ[gk, ib])
    proj_g = lambda P: ((((np.asarray(P)[:, gidx] - gmu.T) / gsd.T)[:, gk]) - mid) @ dirn
    proj_r = lambda P: ((((np.asarray(P)[:, gidx] - rmu.T) / rsd.T)[:, gk]) - mid) @ dirn
    acc = 0.5 * ((proj_g(gen_by_fate[a]) > 0).mean() + (proj_g(gen_by_fate[b]) <= 0).mean())
    if real_by_fate.get(a) is None or real_by_fate.get(b) is None:
        return float(acc), np.nan
    ceil = 0.5 * ((proj_r(real_by_fate[a]) > 0).mean() + (proj_r(real_by_fate[b]) <= 0).mean())
    return float(acc), float(ceil)


def marker_corr_across_ct(cent, targets, fg, gen_by_fate):
    """Marker correlation taken ACROSS CELL TYPES, per gene, then averaged over genes.

    For each marker gene g: correlate its profile over the fates in REAL centroids against its
    profile over the fates in the GENERATED per-fate means, then average those correlations.

        real_g  = [cent[t1][g], cent[t2][g], ...]        (one value per fate)
        gen_g   = [mean(GEN[t1])[g], mean(GEN[t2])[g], ...]
        score   = mean_g  pearson(real_g, gen_g)

    This asks the SPECIFICITY question -- "is this gene high in the right cell types and low in the
    wrong ones" -- which a correlation taken across GENES cannot answer. Across genes, every
    profile is dominated by the shared expression-level component, so a model that barely steers
    scores about as well as one that steers correctly.

    Genes that are CONSTANT across fates on either side carry no cross-fate pattern and their
    correlation is undefined (0/0), not zero: they are dropped and counted, never coerced. That
    matters for sparse generators, where a gene can be zero in every fate.

    Returns (score, n_genes_used, n_fates_used).
    """
    present = [t for t in targets if gen_by_fate.get(t) is not None]
    if len(present) < 3:
        # a correlation over fewer than 3 fates is not a measurement
        return float("nan"), 0, len(present)
    R = np.stack([cent[t][fg] for t in present], 1).astype(np.float64)          # (G, F)
    G = np.stack([np.asarray(gen_by_fate[t])[:, fg].mean(0) for t in present], 1).astype(np.float64)
    Rc = R - R.mean(1, keepdims=True)
    Gc = G - G.mean(1, keepdims=True)
    den = np.sqrt((Rc ** 2).sum(1) * (Gc ** 2).sum(1))
    ok = den > 0
    if not ok.any():
        return float("nan"), 0, len(present)
    r = (Rc[ok] * Gc[ok]).sum(1) / den[ok]
    return float(r.mean()), int(ok.sum()), len(present)
