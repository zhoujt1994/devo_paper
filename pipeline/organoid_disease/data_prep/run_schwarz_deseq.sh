#!/bin/bash
# Launcher of data_prep/schwarz_deseq.py, one stage and one genotype per job (step 6 of methods/3_08_asd_token_effect.md). 33 jobs: TAG in cx_e14 cx_p4 cx_p14, GENO in Ash1l Bckdk Cul3 Hnrnpu Kdm6b Kmt5b
# Ptchd1 Setd5 Trip12 Usp7 Wac (GENO is a prefix of the genotype name).
#   TAG=cx_e14 GENO=Ash1l bash data_prep/run_schwarz_deseq.sh
# Resources used per job: 8 CPUs, 1.3 GB (32 GB requested), 3 minutes.
#SBATCH --job-name=sdeseq
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; H="$DEVO_PAPER_WORK/organoid_disease/schwarz2026"; PY=${DEVO_PY:-python}
TAG=${TAG:?set TAG}; GENO=${GENO:?set GENO}
$PY -u "$G/data_prep/schwarz_deseq.py" "$TAG" "$GENO"
[ -s "$H/deseq_parts/counts_${TAG}_${GENO}.csv" ] || { echo "MISSING OUTPUT"; exit 1; }
echo "SDESEQ_DONE $TAG $GENO"
