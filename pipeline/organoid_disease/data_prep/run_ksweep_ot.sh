#!/bin/bash
# Step 3 of methods/3_01_organoid_atlases_and_trajectories.md: OT couplings and trajectory zarr of one study, over all its days.
#   ORGAN=<study key> bash run_ksweep_ot.sh          (after step 2 of methods/3_01_organoid_atlases_and_trajectories.md for the same study)
# Environment: python with moscot and JAX (GPU), zarr 3.
# Input:  CCA files of step 2 of methods/3_01_organoid_atlases_and_trajectories.md, atlas files of step 1 of methods/3_01_organoid_atlases_and_trajectories.md.
# Output: $DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg/devo_organoid_<study>_ot_alltime_data.zarr and <...>_cttrans.npz
# resources used: 1 GPU; 1 to 14 min per study; peak memory 16 GB (3 days, small study) to 97 GB (13 days, brain)
#SBATCH --job-name=ks_ot
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
ORGAN=${ORGAN:?set ORGAN}
export DEVO_ORG_COUPLING_SPACE=hvg
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
export PYTHONPATH=$HERE/modules:$PYTHONPATH
OUT=$DEVO_PAPER_WORK/organoid_disease/ksweep/datasets_ksweep_hvg
mkdir -p "$OUT"
echo "=== OT study=$ORGAN node=$(hostname) $(date) ==="
python -u "$HERE/data_prep/precompute_ot_organoid.py" --organ "$ORGAN" --alltime --output_dir "$OUT"
Z="$OUT/devo_organoid_${ORGAN}_ot_alltime_data.zarr"
python - "$Z" "$ORGAN" <<'PY'
import sys, numpy as np, zarr
import organoid_common as oc
z = zarr.open_group(sys.argv[1], mode="r"); days = oc.alltime_days(sys.argv[2])
st = np.asarray(z["stage"][0], dtype=str)
assert list(st) == [oc.stage_label(d) for d in days], f"stage mismatch: {list(st)}"
v = z["video"]; assert v.shape[1] == len(days), v.shape
assert np.isfinite(v[:64]).all(), "non-finite in video"
print(f"VERIFIED {sys.argv[1]}  N={v.shape[0]} T={v.shape[1]} G={v.shape[2]}")
print("  stages:", list(st))
PY
echo "OT_DONE $ORGAN $(date)"
