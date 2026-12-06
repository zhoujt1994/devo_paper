#!/usr/bin/env python
"""Scores of the text generators (C2S zero-shot, InstructCell) on the tasks that they can do (step 2 of
methods/2_18_score_cache_and_benchmark_figures.md), with the metric definitions of the other methods.

A text generator receives a prompt that names a cell type and a time point and emits cells. Consequences:
  1. it is told the target cell type and the day (the other methods are not);
  2. it has no source cell, so rollout, the transition maps (Tasks 5, 6) and steering from one source are not defined;
  3. there are no zebrafish generations, so Task 2 is blank.
Computed here: Task 1 (mouse, one-step), Tasks 3 and 4 (E12.5 -> E13.5), and for Task 7 the classification, marker and
pairwise scores of the generated cells of each prompted fate (conditional generation; no source cell is overridden).

Which cells feed which metric: obs.condition == "celltype" cells were prompted with (cell type, day) and form the
per-cell-type groups; obs.condition == "allcelltype" cells (cell_type == "all") were prompted with the day alone and are
the population prediction of the model. Population metrics use the "allcelltype" cells.

Scale: the generated matrices are sparser and smaller than log-normalized data, and a Pearson correlation of
(generated - source) is not invariant to a rescaling of the generated values. The matrices are therefore renormalized
expm1 -> counts per 10,000 -> log1p, the space of the real data (`--scale renorm`, default and used for the paper).

A generated cell type with fewer than TEXTGEN_MIN_CELLS cells (default 3; InstructCell emits 3 cells per cell type and
day, C2S 48) is filled with zeros in Task 1 and is not scored in Tasks 3, 4 and 7.

Inputs   eval_paths.BASE_PRED/textgen/<c2s_zeroshot|instructcell>/generated_mouse_{zeroshot,instructcell}.h5ad
         (pipeline/baselines/inference/make_gen_h5ad.py; a file directly in textgen/ is used first)
         processed mouse atlas (eval_paths.ATLAS), temporal genes (eval_paths.DEGS), eval_paths.T34/pseudobulk_real_late.npz
Outputs  eval_paths.SCORES/textgen/textgen_{t1,t3b,t6}.csv, textgen_t6_pairwise.csv

    python score_textgen_tasks.py [--tasks t1,t3b,t6]
"""
import argparse
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

_SC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SC))
import eval_paths as EP  # noqa: E402

sys.path.insert(0, str(_SC / "t12"))      # analyze_comprehensive
sys.path.insert(0, str(_SC / "t34"))      # laststep_metrics
sys.path.insert(0, str(_SC / "t7"))       # ladder_config, steer_zself

OUT = EP.SCORES / "textgen"
DATA = EP.BASE_PRED / "textgen"

MODELS = {"C2S zero-shot": "zeroshot", "InstructCell": "instructcell"}
# the six held-out mouse targets and the real stage from which each is predicted
PAIRS_T1 = [("E4.5", "E5.25"), ("E6.5", "E6.75"), ("E7.5", "E7.75"),
            ("E8.0", "E8.25"), ("E8.25", "E8.5a"), ("E12.5", "E13.5")]
TOP_DEGS, EPS = 50, 0.01
MIN_CELLS = int(os.environ.get("TEXTGEN_MIN_CELLS", 3))


def renorm(A):
    """log1p of counts per 10,000, the space of the real data."""
    C = np.expm1(np.clip(A, 0, None))
    t = C.sum(1, keepdims=True); t[t == 0] = 1.0
    return np.log1p(C / t * 1e4).astype(np.float32)


def lfc(num, den, eps=EPS):
    return np.log2(np.clip(num, 0, None) + eps) - np.log2(np.clip(den, 0, None) + eps)


def pr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def r2(true, pred):
    ss = np.sum((true - pred) ** 2); tt = np.sum((true - true.mean()) ** 2)
    return float(1 - ss / tt) if tt > 0 else np.nan


_H5 = {}


def gen_path(key, organ="mouse"):
    """The h5ad of one generator: directly in DATA, or in the subfolder that make_gen_h5ad.py writes."""
    name = f"generated_{organ}_{key}.h5ad"
    hits = [DATA / name] if (DATA / name).exists() else sorted(DATA.glob(f"*/{name}"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {name} in {DATA} or in one subfolder of it, found {len(hits)}")
    return hits[0]


def gen_adata(key, organ="mouse"):
    """(X renormalized, X as written, cell_type, day, var_names, condition) of one generator."""
    k = (key, organ)
    if k not in _H5:
        a = ad.read_h5ad(gen_path(key, organ))
        X = np.asarray(a.X.todense() if sp.issparse(a.X) else a.X, dtype=np.float32)
        _H5[k] = (renorm(X), X,
                  np.asarray(a.obs["cell_type"].astype(str).values, dtype=str),
                  np.asarray(a.obs["day"].astype(str).values, dtype=str),
                  np.asarray(a.var_names, dtype=str),
                  np.asarray(a.obs["condition"].astype(str).values, dtype=str))
    return _H5[k]


CT_COND, POP_COND = "celltype", "allcelltype"


# ------------------------------------------------------------------ Task 1: mouse, one-step
_REAL = {}


def task_t1(scale):
    from analyze_comprehensive import load_real as _lr, load_cached_degs, top_temporal_degs

    def load_real(stage, sp_="mouse"):
        if stage not in _REAL:
            _REAL[stage] = _lr(stage, sp_)
        return _REAL[stage]

    rows = []
    for label, key in MODELS.items():
        Xn, Xr, gct, gday, gvar, gcond = gen_adata(key)
        Xg = Xn if scale == "renorm" else Xr
        gctl = np.char.lower(gct)
        for src, tgt in PAIRS_T1:
            Xs, cs, vn = load_real(src, "mouse")
            Xt, ct, _ = load_real(tgt, "mouse")
            assert (np.char.upper(gvar) == np.char.upper(np.asarray(vn, dtype=str))).all(), \
                "gene panel/order mismatch"
            degs = load_cached_degs(src, tgt, TOP_DEGS)
            if degs is None:
                degs = top_temporal_degs(Xs, Xt, TOP_DEGS)
            m = (gday == tgt) & (gcond == CT_COND)       # prompts with a cell type
            mp = (gday == tgt) & (gcond == POP_COND)     # the prompt with the day alone
            if not m.any():
                print(f"  {label}: no generated cells for {tgt}"); continue
            # As in analyze_comprehensive.py: a target cell type needs >= 30 real cells; the source pseudobulk has no
            # cell-count filter.
            valid = [c for c in np.unique(ct) if (ct == c).sum() >= 30]
            pb_true = {c: Xt[ct == c].mean(0) for c in valid}
            pb_cond = {c: Xs[cs == c].mean(0) for c in np.unique(cs)}
            covered = 0
            for c in valid:
                # A target cell type that is absent from the source stage keeps its row: delta and fold change are NaN,
                # profile correlation and r2 are computed.
                has_src = c in pb_cond
                sel = m & (gctl == c)
                # a cell type that the model did not produce is filled with zeros, as in analyze_comprehensive.py
                g = Xg[sel].mean(0) if sel.sum() >= MIN_CELLS else np.zeros(Xg.shape[1], np.float32)
                covered += int(sel.sum() >= MIN_CELLS)
                t = pb_true[c]
                cnd = pb_cond[c] if has_src else None
                rows.append(dict(model=label, target=tgt, cell_type=c, n_gen=int(sel.sum()),
                                 has_source=has_src, ft_regime="held-out",
                                 src_h5ad=f"generated_mouse_{key}.h5ad",
                                 delta_pearson=(pr(g[degs] - cnd[degs], t[degs] - cnd[degs])
                                                if has_src else np.nan),
                                 fc_pearson=(pr(lfc(g[degs], cnd[degs]), lfc(t[degs], cnd[degs]))
                                             if has_src else np.nan),
                                 pearson=pr(g, t), r2=r2(t, g),
                                 delta_pearson_pop=np.nan, fc_pearson_pop=np.nan))
            sp_, tp = Xs.mean(0), Xt.mean(0)
            if mp.sum() >= MIN_CELLS:
                gp = Xg[mp].mean(0)
                dpop = pr(gp[degs] - sp_[degs], tp[degs] - sp_[degs])
                fpop = pr(lfc(gp[degs], sp_[degs]), lfc(tp[degs], sp_[degs]))
            else:
                dpop = fpop = np.nan
            for r in rows:
                if r["model"] == label and r["target"] == tgt:
                    r["delta_pearson_pop"], r["fc_pearson_pop"] = dpop, fpop
            scored = sum(1 for c in valid if c in pb_cond)   # cell types with a source: delta and fold change defined
            print(f"  {label} {src}->{tgt}: {len(valid)} valid CTs, {scored} scored, "
                  f"{covered} of those produced by the model, {int(m.sum())} per-CT cells, "
                  f"{int(mp.sum())} population cells", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------- Tasks 3 and 4: E12.5 -> E13.5, one step
def task_t3b(scale):
    import laststep_metrics as LS
    z = np.load(LS.REAL, allow_pickle=True)
    real, stages = z["mean"], list(z["stages"].astype(str))
    cts = list(z["cell_types"].astype(str))
    i0, i1 = stages.index("E12.5"), stages.index("E13.5")
    gi, _ = LS.meta_degs(z, i0, i1, 0.20, test="anova")
    nl = LS.nonlinear_mask(z, gi, 0.30)
    print(f"  meta-DEG {len(gi)} genes, non-linear subset {int(nl.sum())}", flush=True)
    rows = []
    for label, key in MODELS.items():
        Xn, Xr, gct, gday, _, gcond = gen_adata(key)
        Xg = Xn if scale == "renorm" else Xr
        m = (gday == "E13.5") & (gcond == CT_COND)
        # only E13.5 is replaced: the source of the model is the real E12.5 pseudobulk
        full = np.array(real, float).copy()
        miss = [c for c in cts if (m & (gct == c)).sum() < MIN_CELLS]
        if miss:
            print(f"  {label}: {len(miss)} of 12 CTs under {MIN_CELLS} cells -> {miss}")
        for k, c in enumerate(cts):
            sel = m & (gct == c)
            if sel.sum() >= MIN_CELLS:
                full[k, i1] = Xg[sel].mean(0)
        if miss:
            # a cell type that is not replaced would keep the real E13.5 row and score 1.0, so the model is not scored
            print(f"  {label}: NOT SCORED on T3b -- {len(miss)}/12 CTs below {MIN_CELLS} cells")
            rows.append(dict(model=label, note=f"{len(miss)}/12 CTs < {MIN_CELLS} cells"))
            continue
        a = LS.score(real, full, gi, i0, i1, 0.20)
        b = LS.score(real, full, gi[nl], i0, i1, 0.20)
        rows.append(dict(model=label, **{f"all_{k}": v for k, v in a.items()},
                         **{f"nl_{k}": v for k, v in b.items()}))
        print(f"  {label}: step_r={a['step_r']:.3f} dir={a['step_dir']:.3f}", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------- Task 7: generated cells of the prompted fate
def task_t6(scale):
    """The classifier of score_fidelity.py: top 8 marker genes per fate against the other 8 fates, real E8.5a centroids of
    the 9 fates standardized across fates, nearest centroid by cosine similarity. The pairwise score follows
    score_ladder.py: the two generated populations are projected on the real axis between two fates."""
    import ladder_config as C
    import steer_zself as SZ
    real = ad.read_h5ad(EP.ATLAS / "mouse_data" / f"seurat_object_{C.TARGET_STAGE_TAG}_processed.h5ad").to_memory()
    rct = real.obs["cell_type"].astype(str).str.lower().values
    rX = np.asarray(real.X.toarray() if hasattr(real.X, "toarray") else real.X, dtype=np.float32)
    VAR = real.var_names.values
    TARGETS = C.FULL9
    pmask = np.isin(rct, TARGETS)
    cent = {f: rX[rct == f].mean(0) for f in TARGETS}
    mk = []
    for f in TARGETS:
        mk += list(VAR[np.argsort(cent[f] - rX[pmask & (rct != f)].mean(0))[::-1][:8]])
    mk = list(dict.fromkeys(mk))
    gidx = np.array([np.where(VAR == m)[0][0] for m in mk])
    CM = np.stack([cent[f][gidx] for f in TARGETS])
    mu, sd = CM.mean(0), CM.std(0) + 1e-8

    def zz(M):
        Mz = (M - mu) / sd
        return Mz / (np.linalg.norm(Mz, axis=1, keepdims=True) + 1e-8)

    CZ = zz(CM)
    landed = lambda M: (zz(M[:, gidx]) @ CZ.T).argmax(1)  # noqa: E731
    ceil = {f: float((landed(rX[rct == f]) == i).mean()) for i, f in enumerate(TARGETS)}
    assert np.array_equal(np.sort(gidx), SZ.marker_index(cent, TARGETS, rX, rct, k=8)), \
        "steer_zself.marker_index does not reproduce the marker set of this script"
    print(f"  markers={len(mk)} | real-cell landed ceiling avg={np.mean(list(ceil.values())):.3f}",
          flush=True)
    # marker index (k=8) and the real cells of each fate, as score_ladder.py passes them to SZ.two_way_zself
    _gi8 = SZ.marker_index(cent, TARGETS, rX, rct, k=8)
    REALBY = {f: rX[rct == f] for f in TARGETS}
    rows, pw = [], []
    for label, key in MODELS.items():
        Xn, Xr, gct, gday, gvar, gcond = gen_adata(key)
        assert (np.char.upper(gvar) == np.char.upper(np.asarray(VAR, dtype=str))).all(), \
            "gene panel/order mismatch"
        Xg = Xn if scale == "renorm" else Xr
        gctl = np.char.lower(gct)
        m0 = (gday == C.TARGET_STAGE_TAG) & (gcond == CT_COND)
        # The standardization is across fates, so the generated cells of every fate of this model are collected first.
        # A fate with fewer than MIN_CELLS cells is left out of the statistics and of the output.
        GEN = {f: Xg[m0 & (gctl == f)] for f in TARGETS
               if (m0 & (gctl == f)).sum() >= MIN_CELLS}
        acc_z, _ = SZ.landed_zself(cent, TARGETS, gidx, GEN)
        for i, f in enumerate(TARGETS):
            sel = m0 & (gctl == f)
            if sel.sum() < MIN_CELLS:
                print(f"  {label}: {f} has {int(sel.sum())} cells (<{MIN_CELLS}) -> skip"); continue
            Pm = Xg[sel]
            a = landed(Pm)
            # marker correlation across cell types, as in score_fidelity.py
            fg = np.argsort(cent[f] - rX[pmask & (rct != f)].mean(0))[::-1][:8]
            _mc, _mng, _mnf = SZ.marker_corr_across_ct(cent, TARGETS, fg, GEN)
            rows.append(dict(model=label, forced=f, n_gen=int(sel.sum()),
                             landed_acc=float((a == i).mean()),
                             landed_acc_zself=float(acc_z.get(f, np.nan)), ceiling=ceil[f],
                             marker_corr=_mc, marker_corr_ngene=_mng, marker_corr_nfate=_mnf,
                             marker_corr_own20=pr(Pm[:, fg].mean(0), cent[f][fg]),
                             marker_corr_panel=pr(Pm[:, gidx].mean(0), cent[f][gidx]),
                             plurality_landed=TARGETS[int(np.bincount(
                                 a, minlength=len(TARGETS)).argmax())]))
        # Pairwise score with the anchors of ladder_config.ANCHORS: project the generated cells of two fates on the real
        # axis between the two fates and count the cells on the correct side of the real midpoint. Chance = 0.5.
        for anchor in ("hindbrain", "first heart field"):
            if GEN.get(anchor) is None:
                continue
            for X in TARGETS:
                if X == anchor or GEN.get(X) is None:
                    continue
                g = np.argsort(np.abs(cent[anchor] - cent[X]))[::-1][:30]
                cA, cB = cent[anchor][g], cent[X][g]
                mid, dirn = 0.5 * (cA + cB), (cA - cB)
                _side = lambda M: ((M[:, g] - mid) @ dirn) > 0  # noqa: E731
                acc = 0.5 * (_side(GEN[anchor]).mean() + (~_side(GEN[X])).mean())
                ceil2 = 0.5 * (_side(rX[rct == anchor]).mean() + (~_side(rX[rct == X])).mean())
                # the form on standardized expression, which is the one that the tables report (steer pairwise)
                azm, czm = SZ.two_way_zself(cent, TARGETS, _gi8, GEN, REALBY, anchor, X, k=30)
                pw.append(dict(model=label, anchor=anchor, target=X,
                               two_way=float(acc), ceiling=float(ceil2),
                               two_way_zmk=float(azm), ceiling_zmk=float(czm),
                               n_a=int(len(GEN[anchor])), n_b=int(len(GEN[X]))))
        print(f"  {label}: {sum(r['model'] == label for r in rows)}/9 targets scored", flush=True)
    if pw:
        pd.DataFrame(pw).to_csv(OUT / "textgen_t6_pairwise.csv", index=False)
        _p = pd.DataFrame(pw)
        print("\n  pairwise two-way (chance 0.5):")
        print(_p.groupby("model")[["two_way", "two_way_zmk", "ceiling", "ceiling_zmk"]]
                .mean().round(3).to_string())
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="t1,t3b,t6")
    ap.add_argument("--scale", default="renorm", choices=["renorm", "raw"])
    args = ap.parse_args()
    EP.mkdir(OUT)
    for t in args.tasks.split(","):
        print(f"=== {t.upper()} ({args.scale}) ===", flush=True)
        df = {"t1": task_t1, "t3b": task_t3b, "t6": task_t6}[t](args.scale)
        sfx = "" if args.scale == "renorm" else "_raw"
        p = OUT / f"textgen_{t}{sfx}.csv"
        df.to_csv(p, index=False)
        print(f"wrote {p}  ({len(df)} rows)\n", flush=True)
        if t == "t1":
            ct = df.groupby("model")[["delta_pearson", "fc_pearson", "pearson", "r2"]].mean()
            pop = df.drop_duplicates(["model", "target"]).groupby("model")[
                ["delta_pearson_pop", "fc_pearson_pop"]].mean()
            print(ct.join(pop).round(3).to_string())
        elif t == "t6":
            print(df.round(3).to_string(index=False))
            print("\nmean over the 9 prompted fates:")
            print(df.groupby("model")[["landed_acc", "marker_corr", "ceiling"]]
                  .mean().round(3).to_string())
        else:
            print(df.round(3).to_string(index=False))
    print("TEXTGEN_SCORE_DONE")


if __name__ == "__main__":
    main()
