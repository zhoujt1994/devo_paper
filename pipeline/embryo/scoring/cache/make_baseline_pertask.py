#!/usr/bin/env python
"""Per-task score table of the comparison methods (step 4 of methods/2_18_score_cache_and_benchmark_figures.md; imported by build_model_cache.py).

One row per comparison method, one column per metric of the seven tasks, with the per-data-point values behind every
cell. Three kinds of rows:

1. Floors, ceilings and linear models (ROWS). The construction that stands for a method is chosen per task, and for
   composite rows per metric resolution: per-cell-type columns read the construction that works per cell type, the 16
   population columns (POPCOLS) read the population construction. The values are read with the same function as for the
   Devo models (score_parts.parts).

       row                        Tasks 1, 2 per cell type        Tasks 1, 2 population          Tasks 3, 4
       Resample                   resamplectfulln2500_<species>   copy_source*                   resample rows s0..s2
       Data ceiling               dataceil_<species>              same                           data ceiling rows s0..s2
       Copy                       copyexact (rollout: copyroll)   same                           copy (no change)
       1-NN (bulk)                1nn_bulk                        1nn_bulk                       1-NN (bulk) row
       Mean (bulk)                mean_bulk                       mean_bulk                      mean (train-time bulk)
       1-NN (cell retrieval)      1nn_sc_ct_<species>             1nn_sc_pop_<species>           (not reported)
       Linear bulk (sc emission)  perctlin_adj                    poplin_adj                     lincell
       Linear sc (all traj)       traj_linear_adj_alltime         same                           otrajlin
       Linear bulk (bulk-scored)  linbulk                         linbulk                        linear extrapolation

   Rows whose construction contains a random draw list three draws (the first draw and the replicates r0, r1); the draws
   are averaged within each data point by parts(), in the same way as the three training seeds of a model.
2. CellFlow and STATE (CFST): three seeds per variant. Tasks 1 and 2 are read with parts() over the three seeds of the
   variant and stored on the row of the first seed; Tasks 3 and 4 come from the per-model copy of the Task 3/4 table
   (fan_out_t34.py); Tasks 5 and 6 from the transition tables.
3. Text generators (C2S zero-shot, InstructCell): tables of score_textgen_tasks.py. Their per-cell-type values of Task 1
   are averaged over the (target, cell type) data points on which the latent Devo model has a value.

Cells that baseline_spec.py declares invalid for a method are blanked in the table and in the per-data-point records.

Inputs   the score tables read by score_parts.py; eval_paths.T34/per_arm/<arm>/laststep_onestep_anova.csv;
         eval_paths.STORE/T1/<target>/v2u_hoct_symdrop_latae200r5_s{42,1,2}.csv; eval_paths.SCORES/textgen/textgen_*.csv
Output   eval_paths.SCORES/hoct_baselines_pertask_table.csv (and, through build(points=True), the records of the cache)

    python make_baseline_pertask.py
"""
import glob
import os
import re as _re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_parts as P  # noqa: E402
from score_parts import colname  # noqa: E402
import baseline_spec as BS  # noqa: E402
import eval_paths as EP  # noqa: E402   (put on the path by score_parts)
import manifest as _MF  # noqa: E402

TEXTGEN = EP.SCORES / "textgen"
_SRC_MULT_CACHE = {}


def _src_multiplicity():
    """(anchor, target) -> number of steering sources of that pair, from the scored pairwise table of one Devo arm.
    Returns {} if the table is absent; the caller then keeps the values without replication."""
    if _SRC_MULT_CACHE:
        return _SRC_MULT_CACHE
    try:
        d = pd.read_csv(EP.T7 / "pairwise_metrics_noclip.csv")
    except Exception:
        return {}
    ref = next((m for m in ("hoct_symdrop_s42", "hoct_symdrop_s1") if m in set(d["model"])), None)
    if ref is None:
        return {}
    dd = d[d["model"] == ref]
    g = dd.groupby([dd["anchor"].astype(str).str.lower(),
                    dd["target"].astype(str).str.lower()])["dist_tag"].nunique()
    _SRC_MULT_CACHE.update({k: int(v) for k, v in g.items()})
    return _SRC_MULT_CACHE


def T(**kw):
    d = {k: [] for k in ("sub", "zsub", "roll", "zroll", "td", "ctm", "ctmz",
                         "ctmroll", "ctmzroll", "t6")}
    d.update({k: (v if isinstance(v, list) else [v]) for k, v in kw.items()})
    return d


# (row, category, names for most columns, names for the population columns or None, availability under the cell-type holdout)
ROWS = [
 # Resample: source-stage cells drawn with replacement, 2500 cells. Per-cell-type columns: the draw follows the cell-type
 # composition of the target; population columns: a draw from the whole source stage (the composition of the target is
 # not given to it). Three draws each. Tasks 3 and 4: three repeats (s0, s1, s2) of the per-cell-type draw at E12.5.
 ("Resample", "floor",
  T(sub=["resamplectfulln2500_mouse"] + [f"resamplectfulln2500_mouse_r{_r}" for _r in range(2)],
    zsub=["resamplectfulln2500_zebrafish"] + [f"resamplectfulln2500_zebrafish_r{_r}" for _r in range(2)],
    td=[f"[base] resample / 1-NN sc (same CT, E12.5, n=1000) s{_r}" for _r in range(3)]),
  T(sub=["copy_source_alltime_hoct"] + [f"copy_source_alltime_hoct_r{_r}" for _r in range(2)],
    zsub="copy_source"),
  {"full": "CT-keyed draw (per-CT) / whole-stage draw (pop)", "none": "CT-agnostic"}),
 # Data ceiling: real target cells scored as a prediction (2500 cells; Tasks 3 and 4: 1000 per cell type; Task 7: 250
 # real cells of the specified fate). Three draws.
 ("Data ceiling", "ceiling (real cells)",
  T(sub=["dataceil_mouse"] + [f"dataceil_mouse_r{_r}" for _r in range(2)],
    zsub=["dataceil_zebrafish"] + [f"dataceil_zebrafish_r{_r}" for _r in range(2)],
    td=[f"[base] data ceiling (real E13.5, n=1000) s{_r}" for _r in range(3)],
    t6=["dataceil"] + [f"dataceil_r{_r}" for _r in range(2)]), None,
  {"full": "real data", "none": "real data"}),
 # Copy: the exact source cells of the evaluation zarr (one-step) and the cells of the first stage of the chain carried
 # forward (rollout, `copyroll`).
 ("Copy", "floor",
  T(sub="copyexact", zsub="copyexact_zebra", roll="copyroll", zroll="copyroll",
    td="[base] copy (no change)", ctm="copy_source", ctmz="copy_source",
    ctmroll="copy_rollout", ctmzroll="copy_rollout"), None,
  {"full": "CT-agnostic", "none": "CT-agnostic"}),
 # 1-NN (bulk): pseudobulk of the nearest training condition, scored against real pseudobulk (score_bulk_baselines.py).
 ("1-NN (bulk)", "retrieval (bulk, nearest condition)",
  T(sub="1nn_bulk", zsub="1nn_bulk_zebra",
    td="[base] 1-NN (bulk, nearest condition = all E12.5 cells of the type)",
    t6="1nnbulk"),
  T(sub="1nn_bulk", zsub="1nn_bulk_zebra"),
  {"full": "nearest condition among TRAINING stages", "none": "-"}),
 # Mean (bulk): mean over the training time points of the bulk.
 ("Mean (bulk)", "floor (bulk, time-averaged)",
  T(sub="mean_bulk", zsub="mean_bulk_zebra", td="[base] mean (train-time bulk)"),
  T(sub="mean_bulk", zsub="mean_bulk_zebra"),
  {"full": "time-averaged bulk", "none": "-"}),
 # 1-NN (cell retrieval): per-cell-type columns = real cells of the target cell type at the nearest training stage;
 # population columns = random cells of the nearest training time point (cell type ignored). Three draws each.
 ("1-NN (cell retrieval)", "cell-level retrieval",
  T(sub=["1nn_sc_ct_mouse"] + [f"1nn_sc_ct_mouse_r{_r}" for _r in range(2)],
    zsub=["1nn_sc_ct_zebrafish"] + [f"1nn_sc_ct_zebrafish_r{_r}" for _r in range(2)],
    ctm="1nn_cellret", ctmz="1nn_cellret",
    t6=["1nn"] + [f"1nn_r{_r}" for _r in range(2)]),
  T(sub=["1nn_sc_pop_mouse"] + [f"1nn_sc_pop_mouse_r{_r}" for _r in range(2)],
    zsub=["1nn_sc_pop_zebrafish"] + [f"1nn_sc_pop_zebrafish_r{_r}" for _r in range(2)]),
  {"full": "a real cell OF the target type, resampled", "none": "ORACLE"}),
 # Linear bulk (sc emission): the per-cell-type (per-CT columns) or pooled (population columns) pseudobulk fit, added as a
 # change to each source cell and scored as cells with assigned cell types.
 ("Linear bulk (sc emission)", "learned",
  T(sub="perctlin_adj_hoct", zsub="perctlin_adj_zebra", td="lincell",
    ctm="linbulk_scemit", ctmz="linbulk_scemit"),
  T(sub="poplin_adj_hoct", zsub="poplin_adj_zebra"),
  {"full": "bulk fit applied per source cell; cell-scored throughout", "none": "-"}),
 # Linear sc (all traj): linear fit per trajectory; 2500 predictions drawn from the fixed pool of predictions, three draws.
 ("Linear sc (all traj)", "learned",
  T(sub=["traj_linear_adj_alltime_hoct"] + [f"traj_linear_adj_alltime_hoct_r{_r}" for _r in range(2)],
    zsub=["traj_linear_adj_alltime"] + [f"traj_linear_adj_alltime_r{_r}" for _r in range(2)],
    td="otrajlin",
    ctm="Linear", ctmz="Linear"), None,
  {"full": "UNAVAILABLE - no fitted map for a held-out target CT", "none": "ORACLE"}),
 # Linear bulk (bulk-scored): the per-gene line evaluated at the target day, emitted as profiles and scored against real
 # pseudobulk (score_bulk_baselines.py).
 ("Linear bulk (bulk-scored)", "learned (oracle CT labels)",
  T(sub="linbulk", zsub="linbulk_zebra", td="[base] linear extrapolation"),
  T(sub="linbulk", zsub="linbulk_zebra"),
  {"full": "per-CT cols UNAVAILABLE; pop cols mild", "none": "ORACLE on per-CT cols"}),
]
# The 16 population metrics: 4 quantities x {1step, Iter} x {mouse, zebrafish}. The proportion correlation and the
# cell-type coverage describe the emitted population, so a composite row serves them from its population construction.
POPCOLS = {f"Task{t}_{m}_{q}" for t in (1, 2) for m in ("1step", "Iter")
           for q in ("pop_delta", "pop_logFC", "prop_corr", "CT_coverage")}
assert len(POPCOLS) == 16, POPCOLS


def build(points=False):
    """Return the table of the comparison methods. points=True also returns the per-data-point values.

    This is the only place where the scores of the comparison methods are extracted; build_model_cache.py calls it."""
    _PTS = []
    rows, order = [], []
    P._C.clear()
    for name, cat, tags, poptags, avail in ROWS:
        rec = {"baseline": name, "category": cat,
               "holdout_full": avail["full"], "holdout_none": avail["none"]}
        for task, items in P.TASKS:
            for key, mlab in items:
                c = colname(task, mlab)
                if c not in order:
                    order.append(c)
                use = poptags if (poptags and c in POPCOLS) else tags
                v = [x for x in P.parts(use, key) if x == x]
                rec[c] = np.mean(v) if v else np.nan          # blank, never 0
                _PTS.append((name, c, key, v))
        rows.append(rec)

    # ---- CellFlow / STATE ------------------------------------------------------------------------
    # The reported variants: aligned u, target-u conditioning; STATE at 48,000 steps, CellFlow at 180,000 iterations.
    # One label per seed; seed_groups (code/embryo/seed_groups.py) collapses "<label>", "<label> s1", "<label> s2" into
    # one bar. The STATE (expression) variant is the species-balanced arm (`_bal`).
    CFST = {}
    for _sp, _lab in (("gene", "CellFlow-gene (rp)"), ("pca", "CellFlow-pca (rp)"),
                      ("vae", "CellFlow-vae (rp)")):
        for _sd in (0, 1, 2):
            CFST[f"cf_{_sp}_alnu_s{_sd}_it180000"] = _lab + (f" s{_sd}" if _sd else "")
    for _v, _lab in (("expr", "STATE-expr (rp)"), ("se", "STATE-embed (rp)")):
        for _sfx, _sd in (("", 0), ("_s1", 1), ("_s2", 2)):
            _arm = f"state_{_v}_nc_tgt_bal{_sfx}" if _v == "expr" else f"state_{_v}_nc_tgt{_sfx}"
            CFST[_arm] = _lab + (f" s{_sd}" if _sd else "")
    # Any registered model named "<base>_s<k>" whose <base> is listed above takes the label of <base> + " s<k>".
    for _n in _MF.BY_NAME:
        _m = _re.match(r"^(.*)_s(\d+)$", _n)
        if _m and _m.group(1) in CFST and _n not in CFST:
            CFST[_n] = f"{CFST[_m.group(1)]} s{_m.group(2)}"
    E1 = {"Task1_1step_perCT_delta": "delta_pearson", "Task1_1step_perCT_logFC": "fc_pearson",
          "Task1_1step_pop_delta": "delta_pearson_pop", "Task1_1step_pop_logFC": "fc_pearson_pop",
          "Task1_1step_profile_r": "pearson", "Task1_1step_profile_r2": "r2",
          "Task1_1step_prop_corr": "proportion_corr", "Task1_1step_CT_coverage": "ct_coverage_ratio"}
    # Rollout columns, read from the rollout score tables: the *_gensrc metrics (change against the generated source of
    # the model) and the plain profile correlation and r2.
    E1R = {"Task1_Iter_perCT_delta": "delta_pearson_gensrc",
           "Task1_Iter_perCT_logFC": "fc_pearson_gensrc",
           "Task1_Iter_pop_delta": "delta_pearson_pop_gensrc",
           "Task1_Iter_pop_logFC": "fc_pearson_pop_gensrc",
           "Task1_Iter_profile_r": "pearson", "Task1_Iter_profile_r2": "r2",
           "Task1_Iter_prop_corr": "proportion_corr",
           "Task1_Iter_CT_coverage": "ct_coverage_ratio"}
    E2 = {k.replace("Task1", "Task2"): v for k, v in E1.items()}
    E2R = {k.replace("Task1", "Task2"): v for k, v in E1R.items()}
    T34 = {"Task3_step_dir": "all_step_dir", "Task3_step_r": "all_step_r",
           "Task3_step_CT_corr": "all_swing_ctcorr", "Task3_step_top1_CT": "all_top1ct",
           "Task4_nl_step_r": "nl_step_r", "Task4_nl_step_dir": "nl_step_dir"}
    CTM = {"T5": ("mouse", "Task5"), "T6": ("zebrafish", "Task6")}
    SHARED_CTM = str(EP.T56)

    def t3_t6_from_files(arm, pts=None):
        out = {}
        # Tasks 3 and 4: the row of this model, from its per-model copy of the table (fan_out_t34.py)
        f = EP.T34 / "per_arm" / arm / "laststep_onestep_anova.csv"
        if os.path.exists(f):
            d = pd.read_csv(f).set_index("model")
            if arm in d.index:
                for col, key in T34.items():
                    if key in d.columns:
                        out[col] = float(d.loc[arm, key])
        # Tasks 5 and 6: the transition tables that every other consumer reads, keyed by model name
        for t, (sp, pfx) in CTM.items():
            for rl, tag in (("", ""), ("_rollout", "_Iter")):
                for fn, keys in ((f"ct_alignment{rl}_{sp}.csv",
                                  {"top1": f"{pfx}{tag}_ctmap_top1", "row_r": f"{pfx}{tag}_ctmap_row_r"}),
                                 (f"ct_alignment_offdiag{rl}_{sp}.csv",
                                  {"od_top1": f"{pfx}{tag}_offdiag_top1",
                                   "od_row_r": f"{pfx}{tag}_offdiag_row_r"})):
                    fp = f"{SHARED_CTM}/{fn}"
                    if not os.path.exists(fp):
                        continue
                    e = pd.read_csv(fp)
                    e = e[e.model == arm]
                    if "species" in e.columns:
                        e = e[e.species == sp]
                    for k, col in keys.items():
                        if k in e.columns and len(e):
                            out[col] = float(e[k].mean())
                            # one value per stage pair: these are the data points of the bar
                            if pts is not None:
                                pts[col] = [float(x) for x in e[k].dropna()]
        return out

    # Tasks 1 and 2 of a variant: parts() over its three seeds, in the same way as for the Devo models (per seed keep
    # the (target, cell type) with n_gen >= MIN_NGEN, average the seeds within each data point, then average the data
    # points). The values of the group are stored on the row of the first seed; the other seed rows carry no Task 1/2
    # values.
    _CF_GROUP = {}
    for _arm, _disp in CFST.items():
        _CF_GROUP.setdefault(_re.sub(r" s\d+$", "", _disp), []).append(_arm)
    _CF_SEED0 = {v[0]: k for k, v in _CF_GROUP.items()}          # first listed model of a variant
    _KEYSRC = {"T1": "sub", "T2": "zsub", "T1roll": "roll", "T2roll": "zroll"}
    for arm, disp in CFST.items():
        rec = {"baseline": disp, "category": "learned",
               "holdout_full": "RETRAINED on alltime with the CT holdout (target-side, matching Devo); "
                               "numbers read ONLY from models/%s/eval" % arm, "holdout_none": "-"}
        for c in order:
            rec[c] = np.nan
        for task, MAP in (("T1", E1), ("T2", E2), ("T1roll", E1R), ("T2roll", E2R)):
            if arm in _CF_SEED0:
                _tg = {"sub": _CF_GROUP[_CF_SEED0[arm]], "zsub": _CF_GROUP[_CF_SEED0[arm]]}
                for col, key in MAP.items():
                    _v = [x for x in P.parts(_tg, f"{_KEYSRC[task]}|{key}") if x == x]
                    rec[col] = float(np.mean(_v)) if _v else np.nan
                    if _v:
                        _PTS.append((disp, col, key, _v))
        _ctpts = {}
        for c, v in t3_t6_from_files(arm, _ctpts).items():
            if c in order:
                rec[c] = v
        for c, vals in _ctpts.items():
            if c in order and vals:
                _PTS.append((disp, c, "", vals))
        rows.append(rec)

    # ---- text generators ---------------------------------------------------------------------------
    # Scored by score_textgen_tasks.py with the formulas of the other rows. They are given the target cell type and day
    # in the prompt and have no source cell: only Task 1 (one-step, mouse), Tasks 3 and 4 and Task 7 are defined; every
    # other column stays blank.
    TG = {"C2S zero-shot": "textgen", "InstructCell": "textgen"}
    try:
        t1 = pd.read_csv(TEXTGEN / "textgen_t1.csv")
        t6 = pd.read_csv(TEXTGEN / "textgen_t6.csv")
        try:
            t3b = pd.read_csv(TEXTGEN / "textgen_t3b.csv").set_index("model")
        except FileNotFoundError:
            t3b = None
        # Per-cell-type values of Task 1 are averaged over the (target, cell type) data points on which the Devo model
        # of the figures has a value: >= MIN_NGEN generated cells in at least one seed and a defined metric, per metric.
        # FIG2_DEVO=deployed selects the gene-space model instead of the latent model (default, used for the paper).
        _dv_tpl = "v2u_hoct_symdrop_s{}" if os.environ.get("FIG2_DEVO", "latent") == "deployed" else "v2u_hoct_symdrop_latae200r5_s{}"
        _dvf = [f for s_ in (42, 1, 2) for f in glob.glob(f"{EP.STORE}/T1/*/{_dv_tpl.format(s_)}.csv")]
        _dv = pd.concat([pd.read_csv(f) for f in _dvf], ignore_index=True)
        _dv = _dv[_dv["n_gen"] >= P.MIN_NGEN]
        _TGPARTS = {k: {(str(t), str(c)) for t, c in _dv.dropna(subset=[k])[["target", "cell_type"]].itertuples(index=False)}
                    for k in ("delta_pearson", "fc_pearson", "pearson", "r2")}

        def _tg_on_devo_parts(df, k):
            return df[[(str(t), str(c)) in _TGPARTS[k] for t, c in df[["target", "cell_type"]].itertuples(index=False)]]
        t1ct = pd.DataFrame({k: {m: _tg_on_devo_parts(g, k)[k].mean() for m, g in t1.groupby("model")}
                             for k in ("delta_pearson", "fc_pearson", "pearson", "r2")})
        t1pop = t1.drop_duplicates(["model", "target"]).groupby("model")[
            ["delta_pearson_pop", "fc_pearson_pop"]].mean()
        _t6c = [c for c in ("landed_acc", "landed_acc_zself", "marker_corr") if c in t6.columns]
        # Task 7: the marker correlation on the 5 fates of HARD (as for the Devo models), the multiclass score on all 9.
        t6all = t6
        t6 = t6[t6.forced.isin(P.HARD)]
        t6m = t6.groupby("model")[_t6c].mean()
        t6allm = t6all.groupby("model")[_t6c].mean()
        try:
            t6pw = pd.read_csv(TEXTGEN / "textgen_t6_pairwise.csv")
            t6pwm = t6pw.groupby("model")["two_way_zmk"].mean()
        except FileNotFoundError:
            t6pw, t6pwm = None, None
        for m in TG:
            if m not in t1ct.index:
                continue
            rec = {"baseline": f"[textgen] {m}", "category": "ORACLE (given target CT + day)",
                   "holdout_full": "conditioned on the target cell type and day; no source cell",
                   "holdout_none": "-"}
            for c in order:
                rec[c] = np.nan
            rec["Task1_1step_perCT_delta"] = t1ct.loc[m, "delta_pearson"]
            rec["Task1_1step_perCT_logFC"] = t1ct.loc[m, "fc_pearson"]
            rec["Task1_1step_pop_delta"] = t1pop.loc[m, "delta_pearson_pop"]
            rec["Task1_1step_pop_logFC"] = t1pop.loc[m, "fc_pearson_pop"]
            if t3b is not None and m in t3b.index:
                for _c, _k in (("Task3_step_dir", "all_step_dir"), ("Task3_step_r", "all_step_r"),
                               ("Task3_step_CT_corr", "all_swing_ctcorr"),
                               ("Task3_step_top1_CT", "all_top1ct"),
                               ("Task4_nl_step_r", "nl_step_r"), ("Task4_nl_step_dir", "nl_step_dir")):
                    if _k in t3b.columns and pd.notna(t3b.loc[m, _k]):
                        rec[_c] = float(t3b.loc[m, _k])
            rec["Task1_1step_profile_r"] = t1ct.loc[m, "pearson"]
            rec["Task1_1step_profile_r2"] = t1ct.loc[m, "r2"]
            if m in t6m.index:
                rec["Task7_steer_marker_corr"] = t6m.loc[m, "marker_corr"]
                if "landed_acc_zself" in t6allm.columns:
                    rec["Task7_steer_multiclass"] = t6allm.loc[m, "landed_acc_zself"]
                if t6pwm is not None and m in t6pwm.index:
                    # Weighted by the number of steering sources of each (anchor, target) pair: the Devo models score
                    # each pair once per source, and the data points below are replicated on the same grid.
                    _g = t6pw[t6pw.model == m].dropna(subset=["two_way_zmk"])
                    _mu = _src_multiplicity()
                    if _mu and {"anchor", "target"} <= set(_g.columns):
                        _w = [(float(r.two_way_zmk),
                               max(1, _mu.get((str(r.anchor).lower(), str(r.target).lower()), 1)))
                              for r in _g.itertuples()]
                        rec["Task7_steer_pairwise"] = sum(v * n for v, n in _w) / sum(n for _, n in _w)
                    else:
                        rec["Task7_steer_pairwise"] = float(t6pwm.loc[m])
            # the data points behind these means: per (target, cell type) for Task 1, per target for the population
            # pair, per specified fate for Task 7
            _lab = f"[textgen] {m}"
            _g1, _gp = t1[t1.model == m], t1.drop_duplicates(["model", "target"])
            _gp = _gp[_gp.model == m]
            for _c, _src, _k in (("Task1_1step_perCT_delta", _g1, "delta_pearson"),
                                 ("Task1_1step_perCT_logFC", _g1, "fc_pearson"),
                                 ("Task1_1step_pop_delta", _gp, "delta_pearson_pop"),
                                 ("Task1_1step_pop_logFC", _gp, "fc_pearson_pop"),
                                 ("Task1_1step_profile_r", _g1, "pearson"),
                                 ("Task1_1step_profile_r2", _g1, "r2")):
                _v = (_tg_on_devo_parts(_src, _k) if _k in _TGPARTS else _src)[_k].dropna()
                if len(_v):
                    _PTS.append((_lab, _c, _k, [float(x) for x in _v]))
            if m in t6m.index:
                _g6 = t6[t6.model == m]
                _g6all = t6all[t6all.model == m]
                for _c, _k, _srcdf in (("Task7_steer_multiclass", "landed_acc_zself", _g6all),
                                       ("Task7_steer_marker_corr", "marker_corr", _g6),
                                       ("Task7_steer_pairwise", "two_way_zmk",
                                        t6pw[t6pw.model == m] if t6pw is not None
                                        else pd.DataFrame())):
                    if _k not in _srcdf.columns:
                        continue
                    _v = _srcdf[_k].dropna()
                    # The pairwise score of a text generator does not depend on a source, so each (anchor, target) value
                    # is repeated once per steering source of that pair.
                    if _c == "Task7_steer_pairwise" and {"anchor", "target"} <= set(_srcdf.columns):
                        _mult = _src_multiplicity()
                        if _mult:
                            _rep = []
                            for _, _r in _srcdf.dropna(subset=[_k]).iterrows():
                                _n = _mult.get((str(_r["anchor"]).lower(), str(_r["target"]).lower()), 1)
                                _rep += [float(_r[_k])] * max(1, _n)
                            _v = pd.Series(_rep)
                    if len(_v):
                        _PTS.append((_lab, _c, _k, [float(x) for x in _v]))
            rows.append(rec)
    except FileNotFoundError as e:
        print(f"  textgen sources absent ({e.filename}) -- rows omitted")

    out = pd.DataFrame(rows)[["baseline", "category", "holdout_full", "holdout_none"] + order]

    # Blank every cell that baseline_spec.py excludes for a method, in the table and in the per-data-point records.
    _n = 0
    _INVALID = set()
    for _lab, _sp in BS.SPEC.items():
        if _lab not in out["baseline"].values:
            continue
        _i = out.index[out["baseline"] == _lab][0]
        for _c in order:
            _fam = next((f for f, t in BS.FAM.items() if t(_c)), None)
            if (_fam in _sp["invalid"]) or (_c in _sp.get("invalid_cols", {})) \
                    or (BS.ITER(_c) and not _sp["rollout"]):
                _INVALID.add((_lab, _c))
                if pd.notna(out.at[_i, _c]):
                    out.at[_i, _c] = np.nan
                    _n += 1
    _PTS[:] = [t for t in _PTS if (t[0], t[1]) not in _INVALID]
    if _n:
        print(f"  baseline_spec: blanked {_n} invalid cells (table + per-datapoint records)")
    # A cell with captured data points keeps them (resolution "point"); every other filled cell becomes one record with
    # resolution "agg".
    _have = {(n, c) for n, c, _k, _v in _PTS}
    _recs = [dict(model=n, column=c, key=k, point=i, value=float(x), resolution="point")
             for n, c, k, v in _PTS for i, x in enumerate(v)]
    for _, r in out.iterrows():
        for c in order:
            if (r["baseline"], c) not in _have and pd.notna(r[c]):
                _recs.append(dict(model=r["baseline"], column=c, key="", point=0,
                                  value=float(r[c]), resolution="agg"))
    _PTS = _recs
    EP.mkdir(EP.SCORES)
    out.to_csv(EP.SCORES / "hoct_baselines_pertask_table.csv", index=False, float_format="%.4f")
    n = out[order].notna().sum(axis=1)
    print(f"wrote hoct_baselines_pertask_table.csv ({len(out)} rows x {len(order)} metric cols)")
    for (_, r), k in zip(out.iterrows(), n):
        print(f"  {r.baseline:26s} {k:2d}/{len(order)} filled   [{r.category}]")

    return (out, pd.DataFrame(_PTS)) if points else out


if __name__ == "__main__":
    out = build()
