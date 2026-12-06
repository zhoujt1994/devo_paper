#!/bin/bash
# CCA integration of every consecutive stage pair (step 1 of methods/2_02_embryo_ot_trajectories.md).
#
#   bash pipeline/embryo/data_prep/run_cca_integrations.sh            all 35 pairs, one after the other
#   bash pipeline/embryo/data_prep/run_cca_integrations.sh 7          only pair number 7 (1-based row of the pair table)
#   sbatch --array=1-35 --cpus-per-task=8 --mem=128G --time=12:00:00 run_cca_integrations.sh     (SLURM_ARRAY_TASK_ID = row)
#
# The pair table pipeline/embryo/configs/cca_pairs.tsv gives, per pair, the species, the script and --max_cc_cells:
# the 19 mouse pairs go through factorial_allcools.py (raw counts, all shared genes), the 14 zebrafish pairs and the 2 human pairs
# through regen_cca_species.py (processed 1,925-gene files). --dim_red pca-cca and 30 components for every pair.
#
# Input   $DEVO_PAPER_WORK/embryo/datasets/{mouse_data,zebrafish_data,human_data}/, $DEVO_PAPER_WORK/embryo/e85b/
# Output  $DEVO_PAPER_WORK/embryo/ot/allcools_integrations/pca-cca_rnF/integration_<s1>_<s2>.npz   (35 files; the mouse script
#         also writes the row-normalised variant to pca-cca_rnT/, which no later step reads)
# Needs   a Python environment with ALLCools 1.0.23 and the local change described in methods/2_00_data_and_software.md (Software).
#
# Measured resources: 8 CPUs, 16 GB per CPU requested. Wall time per pair, from the logs of the original runs: mouse pairs up to
# E8.25-E8.5a 22 s to 189 s; mouse pairs from E8.5a-E8.5b on 492 s to 3,413 s; zebrafish and human pairs less than 10 min each.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
TABLE="$HERE/../configs/cca_pairs.tsv"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ONE="${1:-${SLURM_ARRAY_TASK_ID:-}}"
N=$(($(wc -l < "$TABLE") - 1))
for i in $(seq 1 "$N"); do
  [ -n "$ONE" ] && [ "$ONE" != "$i" ] && continue
  IFS=$'\t' read -r SP PAIR SCRIPT MAXCC <<< "$(sed -n "$((i + 1))p" "$TABLE")"
  echo "=== CCA $i/$N species=$SP pair=$PAIR script=$SCRIPT max_cc_cells=$MAXCC ==="
  if [ "$SCRIPT" = "factorial_allcools.py" ]; then
    python -u "$HERE/factorial_allcools.py" --pair "$PAIR" --dim_red pca-cca --max_cc_cells "$MAXCC" --n_components 30
  else
    python -u "$HERE/regen_cca_species.py" --species "$SP" --pair "$PAIR" --max_cc_cells "$MAXCC"
  fi
done
