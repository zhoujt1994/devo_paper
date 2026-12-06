#!/bin/bash
# Steps 3 and 4 of methods/3_03_organoid_benchmark_comparison_methods.md, all runs: STATE and CellFlow from random initialization, organoid data only, on the
# training studies of each of the five folds, three seeds each (STATE 42, 1, 2; CellFlow 0, 1, 2): 30 runs.
#   STATE     48,000 steps, inference with the checkpoints at 24,000 and 48,000 steps
#   CellFlow  180,000 iterations, inference with the saves at 90,000 and 180,000 iterations
# Each run also writes the one-step and rollout predictions of every held-out study of its fold. The paper uses
# STATE at 24,000 and CellFlow at 90,000; the later checkpoints are read only by the checkpoint rule of
# code/organoid_disease/fold_grid.py.
#
# Resources used per run: STATE 1 GPU, 10 CPUs, 120 GB requested (32 GB peak), 1 h 30 min;
#                         CellFlow 1 GPU, 8 CPUs, 200 GB requested (45 GB peak), 37 min.
#
#   bash training/launch_f5_scratch.sh                                   # runs the 30 runs one after the other
#   RUN="sbatch --gres=gpu:1 -c 10 --mem=120G -t 4:00:00 --requeue" bash training/launch_f5_scratch.sh   # one SLURM job per run
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"
RUN=${RUN:-bash}
export MODES="onestep rollout"
n=0
for K in 1 2 3 4 5; do
  for S in 42 1 2; do HELD=fold$K SEED=$S SC_STAMPS="24000 48000" $RUN "$G/training/run_state_loo.sh"; n=$((n+1)); done
  for S in 0 1 2; do HELD=fold$K SEED=$S SC_STAMPS="90000 180000" $RUN "$G/training/run_cf_loo.sh"; n=$((n+1)); done
done
[ $n -eq 30 ] || { echo "ONLY $n OF 30 RUNS"; exit 1; }
echo "LAUNCHED 30 runs"
