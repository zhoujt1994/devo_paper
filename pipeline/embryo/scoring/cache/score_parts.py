"""Data points behind one bar of one metric, read from the score tables of Tasks 1 to 7 (module; steps 3 and 4 of
methods/2_18_score_cache_and_benchmark_figures.md).

`parts(tags, key)` returns the values that the figures average for one model group and one metric: seeds are averaged
within each data point (held-out stage, stage x cell type, stage pair or specified fate); in Tasks 3 and 4 the seeds are
the data points. This is the table-reading part of the script that draws Figures S7 and S8
(code/embryo/plot_figS7_S8_ablation.py holds the same function for the reduced tables of source_data/); here it reads the
complete tables under eval_paths.SCORES, which also hold the comparison methods.

Inputs  eval_paths.T12/ev_{mouse,zebra}[roll]_<target>.csv      Tasks 1 and 2 (analyze_comprehensive.py, collected per target)
        eval_paths.T34/laststep_onestep_anova.csv               Tasks 3 and 4
        eval_paths.T56/ct_alignment[_offdiag][_rollout]_<species>.csv   Tasks 5 and 6
        eval_paths.T7/fidelity_metrics_noclip.csv, pairwise_metrics_noclip.csv   Task 7
"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

sys.path.insert(0, str(P.SRC.parent / "code" / "embryo"))
from benchmark_tasks import TASKS, colname  # noqa: E402,F401   (the task and metric list of the figures)

RS, TD, CTM, DIS = str(P.T12), str(P.T34), str(P.T56), str(P.T7)

# the five fates of the Task 7 marker correlation
HARD = {"hindbrain", "forebrain/midbrain", "spinal cord", "first heart field", "second heart field"}
# metrics with one value per held-out stage (constant over the cell types of a stage in the score table)
POP = ["delta_pearson_pop", "fc_pearson_pop", "delta_pearson_pop_gensrc", "fc_pearson_pop_gensrc",
       "proportion_corr", "ct_coverage_ratio"]

_C = {}


def _csv(pat):
    if pat not in _C:
        fs = sorted(f for g in pat.split("|") for f in glob.glob(g))
        _C[pat] = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None
    return _C[pat]


# A cell type is a data point of a per-cell-type metric only if the model generated at least 30 cells of it (the same
# number that the scorer requires of real cells).
MIN_NGEN = 30


def parts(tags, key, keyed=False):
    """The individual values that a bar averages, for one metric. Empty list = nothing scored.

    keyed=True returns, for the sources sub/zsub/roll/zroll, the same values as a Series indexed by the data point
    ((target,) or (target, cell_type)), after the same filtering and seed averaging."""
    src, col = key.split("|")
    # The rollout sources use the names of sub/zsub (the score tables append `_rollout`), unless the row gives a separate
    # roll=/zroll= name: the copy floor of the rollout is a different construction with a different name (copyroll).
    if src in ("roll", "zroll") and tags.get("zroll" if src.startswith("z") else "roll"):
        tags = tags["zroll" if src.startswith("z") else "roll"]
    else:
        # t6all = the Task 7 predictions of t6, scored on all 9 fates instead of the 5 of HARD
        _sk = "t6" if src == "t6all" else src
        tags = tags["zsub" if src.startswith("z") else "sub"] if src in (
            "sub", "roll", "zsub", "zroll") else tags[_sk]
    if src in ("sub", "roll", "zsub", "zroll"):
        sp = "zebra" if src.startswith("z") else "mouse"
        pre = f"ev_{sp}roll" if src.endswith("roll") else f"ev_{sp}"
        d = _csv(f"{RS}/{pre}_*.csv")
        if d is None or col not in d.columns:
            return []
        # The Devo zebrafish rows carry the infix `_zebra`; the rows of the comparison methods do not. Decided per name
        # by a test of the complete stored name (`_rollout` is appended after the infix).
        suf = "_rollout" if src.endswith("roll") else ""
        if sp == "zebra":
            have = set(d.model)
            t = [(x + "_zebra") if (x + "_zebra" + suf) in have else x for x in tags]
        else:
            t = list(tags)
        if src.endswith("roll"):
            t = [x + "_rollout" for x in t]
        s = d[d.model.isin(t)]
        if col in POP:
            # one value per (model, stage): without this each stage would be weighted by its number of cell types
            s = s.drop_duplicates(subset=["model", "target"]); k = ["target"]
        else:
            # per-cell-type metrics are averaged over the cell types of which the model generated >= MIN_NGEN cells
            if "n_gen" in s.columns:
                s = s[s.n_gen >= MIN_NGEN]
            k = ["target", "cell_type"]
        if keyed:
            return s.groupby(k)[col].mean().dropna()
        return [float(v) for v in s.groupby(k)[col].mean().values if pd.notna(v)]
    if src == "td":
        d = _csv(f"{TD}/laststep_onestep_anova.csv")
        if d is None:
            return []
        d = d.set_index("model")
        return [float(d.loc[x, col]) for x in tags
                if x in d.index and col in d.columns and pd.notna(d.loc[x, col])]
    if src in ("ctm", "ctmz", "ctmroll", "ctmzroll"):
        sp = "zebrafish" if src in ("ctmz", "ctmzroll") else "mouse"
        rl = "_rollout" if src.endswith("roll") else ""
        f = f"{CTM}/ct_alignment_offdiag{rl}_{sp}.csv" if col.startswith("od_") \
            else f"{CTM}/ct_alignment{rl}_{sp}.csv"
        d = _csv(f)
        if d is None or col not in d.columns:
            return []
        if "species" in d.columns:
            d = d[d.species == sp]
        s = d[d.model.isin(tags)]
        return [float(v) for v in s.groupby("pair")[col].mean().values if pd.notna(v)]
    d = _csv(f"{DIS}/pairwise_metrics_noclip.csv" if col.startswith("two_way")
             else f"{DIS}/fidelity_metrics_noclip.csv")
    if d is None or col not in d.columns:
        return []
    s = d[d.model.isin(tags)]
    if not col.startswith("two_way"):
        s = s[s.src == "epi5.5"]              # source cells: E5.5 epiblast
        if src != "t6all":
            s = s[s.forced.isin(HARD)]
        g = s.groupby("forced")[col].mean()
    else:
        k = [c for c in ("anchor", "target", "dist_tag") if c in s.columns]
        g = s.groupby(k)[col].mean()
    return [float(v) for v in g.values if pd.notna(v)]
