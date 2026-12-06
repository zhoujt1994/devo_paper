#!/bin/bash
# Launcher of data_prep/build_disease_ot.py with the arguments of the build that the paper uses (step 1 of methods/3_08_asd_token_effect.md): disease_v3C_trainset.zarr.
#   * 7 diseases with a healthy control of the same study, plus "Autism spectrum disorder" (Li 2023: Control2 -> 36 knockouts)
#   * atlas on the model scale (disease_common.load_atlas)
#   * --holdout_donors: one disease donor and one control donor withheld per eligible disease (Li 2023 is not eligible)
#   * --lane_split "Autism spectrum disorder": the Li 2023 coupling is solved inside each sequencing lane
#   * --stage_mode realday: the stage of a pair is its culture day, snapped to the day grid of the stage tables
#   * culture days that the atlas lacks: Wang 2020 = day 52 (published), Notaras 2022 = day 40 (no published age; chosen)
#   * 64 rows per zarr chunk; 440,000 pairs, 55,000 per disease
# A single run solves the 18 couplings and writes the zarr. Every solve is cached, so a second run of the same command reads
# the cached couplings and only writes.
# Inputs   see build_disease_ot.py; DEVO_OT_PY = python of an environment with moscot and JAX
# Outputs  $DEVO_PAPER_WORK/organoid_disease/disease/disease_v3C_trainset.zarr (+ .holdout_donors.json), disease_v3C_cache/
# Resources used: 1 GPU, 8 CPUs, 18 GB (128 GB requested), 5 minutes for the 18 solves; 3 minutes for the write.
#SBATCH --job-name=dis_otv3C
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; DIS="$DEVO_PAPER_WORK/organoid_disease/disease"; PY=${DEVO_OT_PY:-${DEVO_PY:-python}}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda}       # set JAX_PLATFORMS=cpu to solve on CPUs (about 25 minutes per large group)
mkdir -p "$DIS"
OUT=$DIS/disease_v3C_trainset.zarr
DISEASES="Schizophrenia,Amyotrophic Lateral Sclerosis,Alzheimer's diseases,Fragile-X syndrome,Microcephaly,Neuronal heterotopia,Pitt-hopkins syndrome,Autism spectrum disorder"
$PY -u "$G/data_prep/build_disease_ot.py" --out "$OUT" --cache_dir "$DIS/disease_v3C_cache" \
  --diseases "$DISEASES" --holdout_donors --stage_mode realday --chunk_rows 64 \
  --age_override "Wang, 2020=52;Notaras, 2022=40" --lane_split "Autism spectrum disorder"
# check of the output: the zarr carries Autism and Schizophrenia, has 64-row chunks and is on the model scale
$PY - "$OUT" <<'PY'
import sys, zarr, numpy as np
out = sys.argv[1]
g = zarr.open_group(out, mode="r")
dis = np.char.decode(np.asarray(g["disease"][:, 1]), "ascii")
stg = np.char.decode(np.asarray(g["stage"][:, 1]), "ascii")
u, n = np.unique(dis, return_counts=True); print(dict(zip(u, n)))
assert "Autism spectrum disorder" in u, "Autism missing"
assert "Schizophrenia" in u, "Schizophrenia missing"
assert g["video"].chunks[0] == 64, g["video"].chunks
rs = np.expm1(np.asarray(g["video"][:256]).astype(np.float64).reshape(-1, 1925)).sum(1)
assert np.allclose(rs, 1e4, rtol=1e-3), ("not on the model scale", rs.min(), rs.max())
print("scale check: expm1 row sum", rs.min().round(1), rs.max().round(1))
print("stages:", dict(zip(*np.unique(stg, return_counts=True))))
print("BUILD_OK", out, g["video"].shape)
PY
