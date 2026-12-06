#!/bin/bash
# Step 1 of methods/3_04_organoid_benchmark_scores_and_composition.md: cell-type assignment caches of the organoid study-days, with the cache builder of
# the embryo benchmark (build_pca_cache.py): z-score, PCA (at most 100 components), significant components, and a
# 15-nearest-neighbour index on ALL real cells of the study-day (DEVO_ORG_REAL_BASIS=all).
#   bash build_org_pca.sh [study ...]         (default: the 20 held-out studies; one cache per day of each study)
# A study-day with fewer than 60 cells or with one cell type gets no cache (Fleck days 9, 11 and 12); the scorer then assigns cell
# types by nearest neighbours in gene space.
# Output: $DEVO_PAPER_WORK/embryo/scores/ref/ct_pca_cache/organoid_<study>_d<day>.joblib (the cache folder of the embryo scorer)
# resources used: CPU, 48 GB requested; 1 to 20 min and 4 to 45 GB per study-day (brain study-days read the HNOCA panel file)
#SBATCH --job-name=orgpca
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
HERE=$DEVO_PAPER_REPO/pipeline/organoid_disease
export PYTHONPATH=$DEVO_PKG:$HERE/modules:$PYTHONPATH DEVO_ORG_REAL_BASIS=all
BUILDER=${PCA_CACHE_BUILDER:-$DEVO_PAPER_REPO/pipeline/embryo/scoring/build_pca_cache.py}
STUDIES=${*:-$(python -c "import organoid_common as OC; print(' '.join(s for f in OC.ORGANOID_FOLDS.values() for s in f))" | tail -1)}
for S in $STUDIES; do
  for D in $(python -c "import organoid_common as OC; print(' '.join(str(d) for d in OC.study_days('$S')))" | tail -1); do
    python "$BUILDER" organoid "${S}_d${D}"
  done
done
