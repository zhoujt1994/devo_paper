#!/bin/bash
# Launcher of the text-conditioned generators of the embryo benchmark, mouse (steps 1 to 4 of methods/2_11_baselines_text_generators.md):
# C2S zero-shot (vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation) and InstructCell
# (zjunlp/InstructCell-chat), both used as released, without fine-tuning.
#   STAGE=data   build the prompt list (443 groups of cell type x day) and the single-cell corpus      CPU
#   STAGE=c2s    C2S generation, prompts with (cell type, day), then prompts with the day only        1 GPU
#   STAGE=ic     InstructCell generation, same two prompt sets                                         1 GPU
#   STAGE=h5ad   collect the generations into the h5ads that the scorer reads                          CPU
#   STAGE=all    the four stages in this order (default)
# Three python environments are used; set them before the call (default of each: python):
#   TG_DATA_PY  anndata, zarr, scipy        C2S_PY  cell2sentence 1.2.0, torch 2.6.0, transformers 4.44.2
#   IC_PY       the InstructCell stack (torch 2.0.0, transformers 4.33.3);  INSTRUCTCELL_REPO must be set
# Models are downloaded from Hugging Face on first use; if a token is needed, set HF_TOKEN yourself.
# Resources of the original jobs: 1 GPU, 8 CPUs, 64 GB per generation job, in chunks of at most 2 h that
# continue from the saved pkl; h5ad step 8 CPUs, 48 GB, below 30 min. Elapsed times were not recorded.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
STAGE="${STAGE:-all}"
has() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
cd "$BL_HOME"
if has data; then
  "${TG_DATA_PY:-python}" data_prep/build_devo_data.py --mode corpus --species mouse
  "${TG_DATA_PY:-python}" data_prep/build_devo_data.py --mode gt --species mouse
fi
if has c2s; then
  SPECIES=mouse MODEL=zeroshot "${C2S_PY:-python}" inference/gen_devo.py
  CT_MODE=all SPECIES=mouse MODEL=zeroshot "${C2S_PY:-python}" inference/gen_devo.py
fi
if has ic; then
  SPECIES=mouse "${IC_PY:-python}" inference/gen_ic_devo.py
  CT_MODE=all SPECIES=mouse "${IC_PY:-python}" inference/gen_ic_devo.py
fi
if has h5ad; then
  for m in zeroshot instructcell; do
    "${C2S_PY:-python}" inference/make_gen_h5ad.py --species mouse --model $m
  done
fi
echo TEXTGEN_DONE
