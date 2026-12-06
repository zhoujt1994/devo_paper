<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: STATE](2_10_baselines_state.md) | Next: [Rollout: accuracy over the horizon and embedding of generated cells](2_12_rollout_horizon_and_embedding.md)
# Comparison methods: text-to-cell generators (Cell2Sentence and InstructCell)

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** none on this page (the generated cells of this page enter Figures S2 and S4)

Cell2Sentence (C2S) and InstructCell generate a cell from a text prompt. They receive no source cell: the prompt names the target cell type and the stage, or the stage alone. Both models are used as released, without fine-tuning, and only for mouse. This page builds the list of prompts, runs the two models and collects the generated cells on the 1,925-gene panel. The inputs are the raw-count training zarr and the raw-count mouse atlas ([preprocessing](2_01_embryo_atlases_and_gene_panel.md) and [training data](2_03_embryo_conditions_and_training_data.md)). The four steps are the four stages of one launcher, `run_textgen.sh` (`STAGE=data`, `c2s`, `ic`, `h5ad`; `STAGE=all` runs them in this order). A text generator has no source cell, so only Task 1, Tasks 3 and 4 and Task 7 are defined for it. The generated cells are scored on the page of the [benchmark tables](2_18_score_cache_and_benchmark_figures.md), with the metric definitions of the pages of [Tasks 1 and 2](2_06_expression_change_scores.md), [Tasks 3 and 4](2_14_celltype_specificity_scores.md) and [Task 7](2_17_steering.md). The transition maps of [Tasks 5 and 6](2_15_celltype_transitions.md) and the rollout are not defined for these two rows.

Paths that start with `work/` are below `$DEVO_PAPER_WORK`. Three Python environments are used; name them with `TG_DATA_PY` (anndata, zarr, scipy), `C2S_PY` (cell2sentence) and `IC_PY` (InstructCell). The versions and the models are listed on the [data and software page](2_00_data_and_software.md). The models are downloaded from the Hugging Face hub at first use; set `HF_TOKEN` if the hub asks for a token.

## Step 1. Build the list of prompts and the cell corpus

`build_devo_data.py` is called twice. `--mode gt` reads the raw-count mouse atlas of all 19 stages, maps the Ensembl identifiers to the panel and writes one row per pair of cell type and stage (443 pairs). The generators use this file only as the list of prompts and of gene names. `--mode corpus` samples 120,000 trajectories of the raw-count training zarr (`default_rng(1234)`), groups their cells by stage and cell type, removes duplicates and keeps at most 2,000 cells per group (125,606 cells). The corpus has two uses: the fit that converts a C2S gene rank to an expression value (step 2), and the metadata of the exemplar cell that InstructCell receives (step 3). No model is trained on it.

```bash
STAGE=data bash pipeline/baselines/inference/run_textgen.sh
```

- **Inputs:** `work/embryo/zarr_rawcount/devo_mouse_ot_training_data.zarr` (`BL_RAWCOUNT_ZARR_DIR`); `work/embryo/datasets/mouse_data/seurat_object_<stage>.h5ad` (raw counts, Ensembl identifiers); `seurat_object_E4.5_processed.h5ad` (gene names of the panel); [`pipeline/baselines/configs/mouse_ensembl_to_filt1925.json`](../pipeline/baselines/configs/mouse_ensembl_to_filt1925.json)
- **Outputs:** `work/baselines/textgen/data/mouse_c2s_train_raw.h5ad` (corpus), `mouse_c2s_gt_adata.h5ad` (prompt list)
- **Scripts:** [`pipeline/baselines/inference/run_textgen.sh`](../pipeline/baselines/inference/run_textgen.sh), [`pipeline/baselines/data_prep/build_devo_data.py`](../pipeline/baselines/data_prep/build_devo_data.py); helper modules [`lib/tg_paths.py`](../pipeline/baselines/lib/tg_paths.py) (locations of the text generators), [`lib/bpaths.py`](../pipeline/baselines/lib/bpaths.py), [`lib/paths.sh`](../pipeline/baselines/lib/paths.sh)
- **Resources:** CPU

## Step 2. Generate cells with Cell2Sentence

`gen_devo.py` runs the model `vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation`. For every pair of cell type and stage and for each of three prompt templates, it samples 16 cell sentences (200 genes, `top_k` 50, `top_p` 0.95, at most 384 new tokens), which gives 48 cells per pair. A sentence is filtered to the gene names of the panel and converted to expression with `intercept + slope * log10(rank)`. Slope and intercept are fitted once on 1,024 cells of the corpus (`default_rng(0)`) and cached. The second call (`CT_MODE=all`) names the stage only; these cells are the population prediction of the model for that stage (19 stages).

```bash
STAGE=c2s bash pipeline/baselines/inference/run_textgen.sh
```

- **Inputs:** the two files of step 1; the C2S model
- **Outputs:** `work/baselines/textgen/regen_mouse_zeroshot_all_pb.pkl` and `work/baselines/textgen/allct/regen_mouse_zeroshot_all_pb.pkl` (per prompt template and group: 16 cells x 1,925 genes); `work/baselines/textgen/bench/devo_transformation_metrics.csv` (slope and intercept)
- **Scripts:** [`pipeline/baselines/inference/gen_devo.py`](../pipeline/baselines/inference/gen_devo.py)
- **Resources:** 1 GPU, 8 CPUs, 64 GB of memory requested. Finished groups are read from the pkl, so an interrupted run continues when it is started again.

## Step 3. Generate cells with InstructCell

`gen_ic_devo.py` runs the model `zjunlp/InstructCell-chat` with the code of the InstructCell repository (`INSTRUCTCELL_REPO` must name a checkout). InstructCell emits integer counts over its own vocabulary of 18,961 gene symbols. It is conditioned on the prompt and on the metadata of one exemplar cell, which is one cell of the corpus chosen with `default_rng(0)`. One cell is generated per pair of cell type and stage and per prompt template (3 cells per pair; `top_p` 0.95, `top_k` 50, at most 256 new tokens). The second call (`CT_MODE=all`) names the stage only.

```bash
INSTRUCTCELL_REPO=<checkout of InstructCell> STAGE=ic bash pipeline/baselines/inference/run_textgen.sh
```

- **Inputs:** the two files of step 1; the InstructCell model; `exp_log/gene_vocab.npy` of the InstructCell repository
- **Outputs:** `work/baselines/textgen/IC_res_mouse_prompt_<1|2|3>.pkl` and the same names under `work/baselines/textgen/allct/` (per prompt: one count vector of 18,961 values)
- **Scripts:** [`pipeline/baselines/inference/gen_ic_devo.py`](../pipeline/baselines/inference/gen_ic_devo.py)
- **Resources:** 1 GPU, 8 CPUs, 64 GB of memory requested

## Step 4. Collect the generated cells on the gene panel

`make_gen_h5ad.py` writes one h5ad per generator with one row per generated cell. C2S cells keep the values of step 2. InstructCell counts are converted to log10(1 + counts / total x 10,000) and mapped to the panel by gene symbol in upper case; a panel gene that is absent from the InstructCell vocabulary is set to -1. The columns of `obs` are `model`, `condition` (`celltype`: prompted with cell type and stage; `allcelltype`: prompted with the stage only), `cell_type`, `day` and `prompt` (1 to 3). `var_names` are the 1,925 panel genes in upper case.

```bash
INSTRUCTCELL_REPO=<checkout of InstructCell> STAGE=h5ad bash pipeline/baselines/inference/run_textgen.sh
```

- **Inputs:** the pkl files of steps 2 and 3; `work/baselines/textgen/data/mouse_c2s_gt_adata.h5ad`; `exp_log/gene_vocab.npy` of the InstructCell repository
- **Outputs:** `work/baselines/predictions/textgen/c2s_zeroshot/generated_mouse_zeroshot.h5ad` (22,176 cells: 443 pairs x 48 and 19 stages x 48); `work/baselines/predictions/textgen/instructcell/generated_mouse_instructcell.h5ad` (1,386 cells: 443 x 3 and 19 x 3)
- **Scripts:** [`pipeline/baselines/inference/make_gen_h5ad.py`](../pipeline/baselines/inference/make_gen_h5ad.py)
- **Resources:** CPU, 1 GB, 8 s

## Notes

- The sampling of both language models has no seed. A new generation gives other cells, so the scores of these two rows are obtained again only approximately.
- The generated matrices are not on the scale of the other predictions. The scorer of the text generators renormalises them (expm1, counts scaled to 10,000 per cell, log1p) before it computes a metric.
- The stage names of the prompt list are `E7` and `E8` for E7.0 and E8.0.
- Options that the paper does not use: `MODEL=ft` of `gen_devo.py` (a fine-tuned C2S checkpoint), `SPECIES=human`, and the organoid branches of the two generators.
<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: STATE](2_10_baselines_state.md) | Next: [Rollout: accuracy over the horizon and embedding of generated cells](2_12_rollout_horizon_and_embedding.md)
