#!/bin/bash
# OT couplings and all-time-point trajectory zarrs of the three species (step 2 of methods/2_02_embryo_ot_trajectories.md).
#
#   bash pipeline/embryo/data_prep/run_ot_alltime.sh
#
# One zarr per species with the full stage chain (held-out time points included), all cell types retained, and a per-frame
# `split` tag (train / heldout); 400,000 trajectories per species. The same zarr serves training (training frames only, selected by
# the data loader) and evaluation. The species write separate zarrs and run one after the other.
#
# Input   CCA integrations of step 1 of methods/2_02_embryo_ot_trajectories.md; processed stage files (step 2 of methods/2_01_embryo_atlases_and_gene_panel.md)
# Output  $DEVO_PAPER_WORK/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr
# Needs   a Python environment with moscot 0.5.0 and JAX.
#
# Measured resources: 1 GPU (H100), 8 CPUs, 16 GB per CPU requested; 64 min wall time for the three species together.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
NTRAJ=${NTRAJ:-400000}
OUT="$DEVO_PAPER_WORK/embryo/zarr"
mkdir -p "$OUT"
cd "$HERE"
echo "=== all-time-point OT: n_traj=$NTRAJ -> $OUT ==="
for SP in mouse zebrafish human; do
    echo "----- $SP -----"
    python -u precompute_ot_corrected.py --species "$SP" \
        --only_alltime --n_trajectories "$NTRAJ" --output_dir "$OUT"
done
echo "ALLTIME_BUILD_DONE"
