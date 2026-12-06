#!/bin/bash
# Step 2 of methods/3_01_organoid_atlases_and_trajectories.md: CCA of every pair of consecutive days WITHIN one study.
#   ORGAN=<study key of modules/organoid_common.py> bash run_ksweep_cca.sh
# Run it for the 24 studies of the five-fold benchmark (20 held-out studies and 4 train-only studies):
#   for S in $(python -c "import organoid_common as OC; print(' '.join([s for f in OC.ORGANOID_FOLDS.values() for s in f] + OC.ORGANOID_FOLD_TRAIN_ONLY))"); do ORGAN=$S bash run_ksweep_cca.sh; done
# Environment: python with ALLCools (patched, see methods/3_00_data_and_software.md), scanpy, anndata.
# Input:  atlas files of step 1 of methods/3_01_organoid_atlases_and_trajectories.md.   Output: $DEVO_PAPER_WORK/organoid_disease/organoid_cca/<study>_hvg/integration_day<d1>_day<d2>.npz
# Pairs whose file exists are skipped, so a restarted job resumes.
# resources used: CPU only; brain studies 10 to 16 min and 103 GB (the full HNOCA atlas is read); HEOCA studies 1 to 2 min, 4 to 19 GB
#SBATCH --job-name=ks_cca
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
ORGAN=${ORGAN:?set ORGAN}
export DEVO_ORG_COUPLING_SPACE=hvg
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
export PYTHONPATH=$HERE/modules:$PYTHONPATH
echo "=== CCA study=$ORGAN node=$(hostname) $(date) ==="
python -u "$HERE/data_prep/organoid_cca.py" --organ "$ORGAN" --alltime
# Check the output folder that the writer uses, and count against the number of consecutive pairs.
CCADIR=$DEVO_PAPER_WORK/organoid_disease/organoid_cca/${ORGAN}_hvg
NP=$(ls "$CCADIR"/integration_day*.npz 2>/dev/null | wc -l)
EXP=$(python -c "import organoid_common as oc;print(len(oc.alltime_days('$ORGAN'))-1)")
echo "CCA pairs in $CCADIR: $NP / expected $EXP"
[ "$NP" = "$EXP" ] || { echo "CCA_INCOMPLETE $ORGAN $NP/$EXP"; exit 1; }
echo "CCA_DONE $ORGAN $(date)"
