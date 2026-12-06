#!/bin/bash
# Launcher of data_prep/make_tokens_v2.py (step 5 of methods/3_06_asd_mouse_cortex_data.md): the ESM-2
# embedding of the 11 mouse proteins runs on a GPU. The ESM-2 model is read from the Hugging Face cache (HF_HUB_OFFLINE=1);
# unset HF_HUB_OFFLINE to download it.
# Inputs and outputs: see make_tokens_v2.py. Resources used: 1 GPU, 4 CPUs, 0.6 GB (24 GB requested), 12 s.
# resources used: 1 GPU, 0.6 GB peak memory, 12 s
#SBATCH --job-name=schw_tok
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:30:00
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; H="$DEVO_PAPER_WORK/organoid_disease/schwarz2026"; PY=${DEVO_PY:-python}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE-1}
$PY -u "$G/data_prep/make_tokens_v2.py"
[ -s "$H/tables/GPT_embeddings_drug_schwarz2.tsv" ] && [ -s "$H/tables/GPT_embeddings_disease_schwarz2.tsv" ] || { echo "MISSING TABLE"; exit 1; }
echo "TOK_DONE"
