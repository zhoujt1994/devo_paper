#!/bin/bash
# Step 4 of methods/3_03_organoid_benchmark_comparison_methods.md: CellFlow from random initialization on the training studies of one fold of the organoid
# five-fold benchmark, then one-step and rollout inference on every held-out study of the fold.
#
# Training runs the CellFlow training script of the embryo benchmark (cellflow_xspecies.py of the baselines group)
# with CF_LOO_HELD=fold<k>: the units are the training studies of the fold (within-study OT builds, HVG coupling
# space), no embryo data (CF_LOO_EMBRYO=0), 180,000 iterations, model saved at 90,000 and 180,000 iterations.
# Recipe as the CellFlow model of the embryo benchmark: gene space, random pairs, shared developmental coordinate u,
# target u only, default architecture. The paper uses the save at 90,000 iterations (tags f5cfscratch90000_s<seed>).
# CellFlow has no resume: a preempted job starts again.
#
# Inputs   HELD=fold<1-5>, SEED (0, 1, 2 in the paper)
#          $DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg/devo_organoid_<study>_ot_alltime_data.zarr
#          the Copy files of the fold studies (step 2 of methods/3_03_organoid_benchmark_comparison_methods.md), read by the inference script
# Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/cellflow/cf_loo_scratch_<HELD>_s<SEED>/checkpoint/sweep/cf_loo_scratch_<HELD>_s<SEED>_it{90000,180000}_CellFlow.pkl   (about 25 GB each)
#          $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5cfscratch{90000,180000}_s<SEED>_{1s,ro}_<study>_*.npy
# Resources used: 1 GPU, 8 CPUs, 45 GB peak memory (200 GB requested), 37 minutes per fold and seed.
# CELLFLOW_PY must be the python of the CellFlow environment.
#
#   HELD=fold1 SEED=0 bash training/run_cf_loo.sh
set -e
HELD=${HELD:?set HELD=fold<1-5>}; SEED=${SEED:?set SEED}
[[ "$HELD" =~ ^fold([1-5])$ ]] || { echo "HELD must be fold<1-5>, got $HELD"; exit 1; }
K=${BASH_REMATCH[1]}
source "$(dirname "${BASH_SOURCE[0]}")/../../baselines/lib/paths.sh"      # sources pipeline/env.sh; defines BL_HOME, STATE_BIN, CELLFLOW_PY
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; W="$DEVO_PAPER_WORK/organoid_disease/fold/cellflow"
PY=${DEVO_PY:-python}
CF_TRAIN_SCRIPT=${CF_TRAIN_SCRIPT:-$BL_HOME/training/cellflow_xspecies.py}      # script of the baselines group
export LOO_FOLD=$K DEVO_BL_PREFIX=f5_
STUDIES_RUN=$($PY -c "import sys; sys.path.insert(0, '$G/modules'); import organoid_common as OC; print(' '.join(OC.ORGANOID_FOLDS[$LOO_FOLD]))" | tail -1)
[ -n "$STUDIES_RUN" ] || { echo "NO FOLD STUDIES"; exit 1; }
export CF_RANDOM_PAIRS=1 BASE_SHARED_U=1 BASE_SRC_COND=0 CF_TUTORIAL_ARCH=0 CF_SPACE=gene CF_BALANCED=0
export CF_SEED=$SEED CF_TRAIN_SEED=$SEED CF_LOO_HELD=$HELD
# read by the fold branch of the training script: folder of organoid_common.py and folder of the within-study OT builds (step 3 of methods/3_01_organoid_atlases_and_trajectories.md)
export ORGANOID_CODE=$G/modules CF_LOO_ZARR_DIR=${DEVO_KSWEEP_DIR:-$DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg}
unset CF_ORGANOID || true
export CF_LOO_EMBRYO=0; unset CF_INIT || true
TOTAL=180000; EVERY=90000; STAMPS="${SC_STAMPS:-90000 180000}"      # scored saves, multiples of 90000
ARM=cf_loo_scratch_${HELD}_s${SEED}
export CF_PREFIX=$ARM CF_OUT_DIR=$W/$ARM/checkpoint CF_SWEEP_DIR=$W/$ARM/checkpoint/sweep CF_SWEEP_EVERY=$EVERY
mkdir -p "$CF_SWEEP_DIR"
echo "=== CellFlow LOO | held=$HELD seed=$SEED mode=scratch total=$TOTAL init=none ==="
export CF_SWEEP_ONLY=$(echo $STAMPS | tr ' ' ',') CF_SKIP_FINAL=1      # only the scored saves are written
HAVE=1; for IT in $STAMPS; do [ -s $CF_SWEEP_DIR/${ARM}_it${IT}_CellFlow.pkl ] || HAVE=0; done
[ $HAVE = 1 ] && echo "all stamps present, training skipped" || $CELLFLOW_PY "$CF_TRAIN_SCRIPT" $TOTAL $EVERY
for IT in $STAMPS; do
  CK=$CF_SWEEP_DIR/${ARM}_it${IT}_CellFlow.pkl; [ -f "$CK" ] || { echo "NO STAMP $CK"; exit 1; }
  for M in ${MODES:-onestep rollout}; do LOO_MODE=$M METHOD=cf TAG=f5cfscratch${IT}_s${SEED} CKPT=$CK STUDIES="$STUDIES_RUN" bash "$G/inference/run_bl_loo_infer.sh"; done
done
echo "CF_LOO_DONE $ARM"
