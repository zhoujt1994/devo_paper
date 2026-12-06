#!/bin/bash
# Raw-count mirror of the all-time-point zarrs, then the `split` array (step 5 of methods/2_03_embryo_conditions_and_training_data.md).
#
#   bash pipeline/embryo/data_prep/run_rawcount_alltime.sh                 three species, one after the other
#   bash pipeline/embryo/data_prep/run_rawcount_alltime.sh mouse           one species
#   sbatch --array=0-2 --cpus-per-task=8 --mem=200G --time=12:00:00 run_rawcount_alltime.sh
#
# The OT step is not repeated: every frame of the all-time-point zarr is matched to its cell by a hash of the processed vector and
# the raw counts of that cell are written. Check the unmatched fraction that the log prints; it must be 0 for the training frames.
#
# Counts above 65,535 (mouse E5.25, E5.5, E6.25, E6.5) are stored as they are and the mouse array becomes uint32. The build prints
# the number of such entries.
#
# Input   $DEVO_PAPER_WORK/embryo/zarr/ (step 2 of methods/2_02_embryo_ot_trajectories.md), raw and processed stage files, gene maps of step 4 of methods/2_03_embryo_conditions_and_training_data.md
# Output  $DEVO_PAPER_WORK/embryo/zarr_rawcount/devo_<species>_ot_alltime_data.zarr
#
# Measured resources: 8 CPUs, 200 GB requested, one array task per species; the mouse task took 15 min and peaked at 151 GB.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
mkdir -p "$DEVO_PAPER_WORK/embryo/zarr_rawcount"
ALL=(mouse zebrafish human)
if [ -n "${1:-}" ]; then SPECIES=("$1"); elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then SPECIES=("${ALL[$SLURM_ARRAY_TASK_ID]}"); else SPECIES=("${ALL[@]}"); fi
for SP in "${SPECIES[@]}"; do
  python "$HERE/build_rawcount_otv4_zarr.py" --species "$SP"
  python "$HERE/add_split_to_rawcount.py" --species "$SP"
  echo "RAWCOUNT_ALLTIME_DONE $SP"
done
