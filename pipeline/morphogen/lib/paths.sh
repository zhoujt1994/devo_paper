# Locations of the morphogen pipeline for shell launchers (helper, sourced by every launcher of pipeline/morphogen).
# Inputs: pipeline/env.sh (DEVO_PAPER_REPO, DEVO_PAPER_DATA, DEVO_PAPER_WORK) and DEVO_PKG. Outputs: none.
# The values equal those of lib/mpaths.py.
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
export MORPH_PIPE="$DEVO_PAPER_REPO/pipeline/morphogen"
export MORPH_WORK="$DEVO_PAPER_WORK/morphogen"
export MORPH_DS="$MORPH_WORK/datasets"       # `../datasets` of the Devo data loader (see methods/4a_00_data_and_software.md)
export MORPH_R2="$MORPH_WORK/deployed"
export MORPH_OTM="$MORPH_WORK/ot_pairing/morph"
export MORPH_CV="$MORPH_WORK/morph_cv"
export MORPH_BG="$MORPH_WORK/morph_bg"
export MORPH_DOSE="$MORPH_WORK/morph_dose"
# Stage tables of the embryo model (the morphogen runs read the stage "organoid culture day 10" from them).
# They are written by pipeline/embryo (data_prep/make_alltime_stage_tables.py); set the two variables if they are
# stored elsewhere.
export MORPH_STAGE_U="${MORPH_STAGE_U:-$DEVO_PAPER_WORK/embryo/datasets/stage_U_label_v2_alltime.tsv}"
export MORPH_STAGE_EMBED="${MORPH_STAGE_EMBED:-$DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_stage_alltime.tsv}"
# Table of the numeric dose features of every cocktail (data_prep/build_gf_dose_embeddings.py).
export MORPH_GF_TABLE="${MORPH_GF_TABLE:-$MORPH_DS/DOSE_embeddings_growth_factor.tsv}"
# Devo package first, then the scripts of this pipeline that are imported by name.
export PYTHONPATH="$DEVO_PKG:$MORPH_PIPE/training:$MORPH_PIPE/inference:$MORPH_PIPE/lib:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
# The data loader of the Devo package reads `../datasets/GPT_embeddings_{species,drug,disease}.tsv` relative to the
# working directory. A launcher calls morph_cd <run folder>, which links <run folder>/../datasets to $MORPH_DS.
morph_cd () {
  mkdir -p "$1"
  [ -e "$1/../datasets" ] || ln -s "$MORPH_DS" "$1/../datasets"
  cd "$1"
}
