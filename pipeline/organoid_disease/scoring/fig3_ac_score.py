#!/usr/bin/env python
"""Step 2 of methods/3_04_organoid_benchmark_scores_and_composition.md: score table of one held-out study of the organoid five-fold benchmark.

    python fig3_ac_score.py <study> <onestep|rollout>

Every model with predictions for the study is scored with the scorer of the embryo benchmark (analyze_comprehensive.py with
`--species organoid` of the embryo pipeline), one call per target day with the pair <study>_d<target>:<study>_d<previous day>.
So the cell-type vote (z-score -> PCA -> significant PCs -> 15 nearest real cells, caches of step 1 of methods/3_04_organoid_benchmark_scores_and_composition.md), the DEG set (top 50 by
|rank-sum|), and the gates on the number of source cells are those of Figure 2. Environment of the scorer: DEVO_NO_CLIP_GEN=1,
DEVO_ORG_REAL_BASIS=all (real cells = all cells of the study and day), DEVO_SRC_MIN_CELLS and the related variables unset.

The predictions are not copied. Links with the name that the scorer expects, pred_<model>_<study>_d<target>_unknown.npy, are made in
one folder per mode (the tag `f5_copy` exists in both modes). One-step files (pred_<tag>_<study>_d<src>_d<tgt>_unknown.npy) are
linked under <tag>; rollout files have the target form already. The first target of a rollout has no generated source (its input
is the real first day), so its *_gensrc values are empty.

Models (prediction tags)
  dA_f5la_<study>_s<seed>[_s<step>]   Devo fold model (no step in the tag = step 40,000)       step 3 of methods/3_02_organoid_benchmark_devo.md
  dA_f5zs_<study>_s<seed>             Devo embryo model, zero-shot                             step 4 of methods/3_02_organoid_benchmark_devo.md
  f5stscratch<step>_s<seed>, f5cfscratch<iter>_s<seed>     STATE and CellFlow fold models      step 5 of methods/3_03_organoid_benchmark_comparison_methods.md
  f5stzs_s<seed>, f5cfzs_s<seed>      STATE and CellFlow embryo models, zero-shot              step 6 of methods/3_03_organoid_benchmark_comparison_methods.md
  f5_copy, f5_dtlin(thr15)(ct|pop)    Copy and Linear                                          step 2 of methods/3_03_organoid_benchmark_comparison_methods.md
  The patterns also accept the tags of models that are in the tables of source_data/ but are not drawn in the paper (models initialized
  from the embryo models: dA_f5lf_*, f5stft*, f5cfft*; the zero-shot variant with stage text dA_f5zt_*).

Inputs   WORK/organoid_disease/fold/preds/                  predictions of all models
         atlas files of step 1 of methods/3_01_organoid_atlases_and_trajectories.md (real cells), cell-type caches of step 1 of methods/3_04_organoid_benchmark_scores_and_composition.md
Outputs  WORK/organoid_disease/fold/fold_ac/scores_<mode>/<study>.csv   (copy to source_data/organoid_disease/fold_scores/scores_<mode>/)
         WORK/organoid_disease/fold/fold_ac/scores_<mode>/_<study>_d<t>.csv   per target day
"""
import glob, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK
import pandas as pd
import organoid_common as OC

SRC = str(WORK / "organoid_disease" / "fold" / "preds")
R = str(WORK / "organoid_disease" / "fold" / "fold_ac")
# scorer of the embryo benchmark
SCORER = Path(os.environ.get("DEVO_SCORER", REPO / "pipeline" / "embryo" / "scoring" / "t12" / "analyze_comprehensive.py"))
study, mode = sys.argv[1], sys.argv[2]
_EXCL = os.environ.get("FIG3_AC_EXCLUDE", "").strip()      # regular expression: tags to skip
days = sorted(int(x) for x in OC.study_days(study))
L = f"{R}/preds_{mode}"; os.makedirs(L, exist_ok=True); os.makedirs(f"{R}/scores_{mode}", exist_ok=True)

sfx = "1s" if mode == "onestep" else "ro"
pat_dev = [rf"dA_f5la_{study}_s(42|1|2)(_s0(08|16|24|32)000)?_{sfx}",
           rf"dA_f5z[st]_{study}_s(42|1|2)_{sfx}",
           rf"dA_f5lf_{study}_s(42|1|2)(_s0(08|16|24|32)000)?_{sfx}"]
pat_bl = [rf"f5(stft1600|stft4800|cfft6000|cfft18000|stscratch24000|stscratch48000|cfscratch90000|cfscratch180000|stzs|cfzs|stftlong24000|stftlong48000|cfftlong90000|cfftlong180000)_s\d+_{sfx}"]
pat_floor = ([r"f5_copy", r"f5_dtlin(thr15|)(ct|pop)"] if mode == "onestep" else [r"f5_copy", r"f5_dtlin(ct|pop)"])
models, n_link = set(), 0
for f in glob.glob(f"{SRC}/pred_*_{study}_d*_unknown.npy"):
    b = os.path.basename(f)
    m2 = re.fullmatch(rf"pred_(.+)_{study}_d(\d+)_d(\d+)_unknown\.npy", b)        # pair form
    m1 = re.fullmatch(rf"pred_(.+)_{study}_d(\d+)_unknown\.npy", b)               # target form
    if mode == "onestep" and m2:
        tag, tgt = m2.group(1), m2.group(3)
    elif mode == "rollout" and m1 and not m2:
        tag, tgt = m1.group(1), m1.group(2)
    else:
        continue
    if not any(re.fullmatch(p, tag) for p in pat_dev + pat_bl + pat_floor):
        continue
    if _EXCL and re.search(_EXCL, tag):
        continue
    dst = f"{L}/pred_{tag}_{study}_d{tgt}_unknown.npy"
    if os.path.islink(dst) or os.path.exists(dst):
        if os.path.realpath(dst) != os.path.realpath(f):
            os.remove(dst)
    if not os.path.exists(dst):
        os.symlink(f, dst); n_link += 1
    models.add(tag)
models = sorted(models)
print(f"{study} {mode}: {len(models)} models, {n_link} new links", flush=True)
if not models:
    sys.exit(f"no models for {study} {mode}")

env = dict(os.environ, DEVO_NO_CLIP_GEN="1", DEVO_ORG_REAL_BASIS="all")
env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "modules") + os.pathsep + env.get("PYTHONPATH", "")
for k in ("DEVO_SRC_MIN_CELLS", "DEVO_REALSRC_MIN_CELLS", "DEVO_GENSRC_MIN_CELLS", "DEVO_ZSCORE_STATS", "DEVO_LEGACY_FC_RATIO"):
    env.pop(k, None)
parts = []
for prev, t in zip(days[:-1], days[1:]):
    out = f"{R}/scores_{mode}/_{study}_d{t}.csv"
    subprocess.run([sys.executable, "-u", str(SCORER), "--predictions_dir", L, "--models", ",".join(models),
                    "--species", "organoid", "--pair", f"{study}_d{t}:{study}_d{prev}", "--cond_mode", "unknown", "--out_csv", out],
                   check=True, cwd=str(SCORER.parent.parent), env=env)
    if os.path.exists(out) and os.path.getsize(out) > 1:
        parts.append(pd.read_csv(out))
d = pd.concat(parts, ignore_index=True)
d.to_csv(f"{R}/scores_{mode}/{study}.csv", index=False)
print(f"FIG3_AC_DONE {study} {mode}: {len(d)} rows, {d.model.nunique()} models, targets {sorted(d.target.unique())}", flush=True)
