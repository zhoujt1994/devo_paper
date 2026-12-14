<!-- nav -->
[Contents](README.md) | Next: [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md)
# Embryo section: data, software and conventions

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** the whole section, from "We trained Devo on mouse, zebrafish, and human embryos ..." to "To test the design choices described above, we performed ablations ..."  
**Figures:** 1 (schematic), 2, S1 to S8

This page lists what a reader needs before the first step of the embryo section: the downloaded data sets, the software, the locations, and the conventions that the pages 2_01 to 2_19 rely on. The pages follow the paragraphs of the Results section. Pages 2_01 to 2_04 build the training data and train the models. Pages 2_05 and 2_06 run the benchmark inference and score the expression change (Tasks 1 and 2). Pages 2_07 to 2_11 describe the comparison methods. Pages 2_12 to 2_17 follow the remaining paragraphs (rollout, gene programs, cell-type transitions, fate attribution, steering). Page 2_18 builds the score cache and draws the benchmark figures. Page 2_19 covers the ablation. Figure 1 is a schematic that was drawn by hand, and no script belongs to it.

## Downloaded data

All paths are below `$DEVO_PAPER_DATA`.

| data set | what it is | accession or URL | path that the scripts expect |
|---|---|---|---|
| Mouse embryo atlas | 20 stage files, E3.5 to E13.5 with E8.5a and E8.5b, Seurat objects `seurat_object_<stage>.rds` | see the data availability statement of the paper | `embryo/mouse_data/` |
| Zebrafish embryo atlas | 15 stage files, 3.3 to 24 hours post fertilization, Seurat objects `seurat_object_hpf<h>.rds` | see the data availability statement of the paper | `embryo/zebrafish_data/` |
| Human embryo atlas | Carnegie stages 12 to 16: `GSE157329_raw_counts.mtx.gz`, `GSE157329_cell_annotate.txt.gz`, `GSE157329_gene_annotate.txt.gz` | GEO GSE157329 | `embryo/human_data/` |
| Homology table | `HOM_AllOrganism.rpt`: orthologs of mouse, zebrafish and human (column `DB Class Key`) | see the data availability statement of the paper | `embryo/HOM_AllOrganism.rpt` |
| Gene Ontology library | Enrichr library file `GO_Biological_Process_2023` (only step 4 of [Attribution of predicted fates to source genes](2_16_fate_attribution.md)) | Enrichr | `genesets/GO_Biological_Process_2023.gmt` |

Three small inputs are stored in the repository, and no script of the repository writes them. `source_data/embryo/tome_edges.csv` holds the lineage edges of the published mouse lineage tree (578 edges; derived from Table S4 of the atlas publication). [`pipeline/embryo/configs/ensembl_to_symbol_mouse.json`](../pipeline/embryo/configs/ensembl_to_symbol_mouse.json) maps mouse Ensembl identifiers to symbols. `source_data/embryo/human_to_mouse_1925.json` and [`pipeline/embryo/configs_eval/panel_human_mouse.tsv`](../pipeline/embryo/configs_eval/panel_human_mouse.tsv) give the mouse symbol of every gene of the panel for axis labels and tables.

## Software

**Devo package.** The model, the training loop and the sampler are in the Devo package, which is a separate repository. Set `DEVO_PKG` to a checkout of the repository [siyuh/Devo](https://github.com/siyuh/Devo), commit `73c55218d143b5a271d628fce44335ef36e7827f`. The models of this section were trained with an earlier state of the same code (branch `latent-model` of the development repository, commit `1a448a8a5b4595504419777dfa22046257ba68eb`); the public commit gave bit-identical weights and generated cells in every case of its test `tests/equivalence`. The scripts of this section use the package in two ways: `devo.preprocess_utils` and `devo.utils` (data preparation), and its entry points for training and sampling (`devo.script_util`, `devo.model`, `devo.diffusion`, `devo.train_utils`, `devo.sample_utils`). The variants of the model are selected through arguments of the training script and through `DEVO_*` environment variables that the package reads.

**Python environments.**

| used by | versions |
|---|---|
| preprocessing, CCA integration of zebrafish and human, condition tables, training, inference, all scoring | Python 3.12.7, torch 2.5.1, accelerate 1.13.0, numpy 2.2.6, pandas 2.3.2, scipy 1.16.1, scanpy 1.11.4, anndata 0.12.2, zarr 3.1.2, h5py 3.14.0, joblib 1.5.2, scikit-learn 1.7.1, statsmodels 0.14.5, ALLCools 1.0.23 (with the local change below), openTSNE 1.0.2, pynndescent 0.5.13, mygene |
| CCA integration of mouse | Python 3.10.18, ALLCools 1.0.23 (with the local change below), scanpy 1.10.1, anndata 0.10.9, numpy 1.26.4, scikit-learn 1.5.0 |
| optimal transport | Python 3.12.12, moscot 0.5.0, ott-jax 0.6.0, jax 0.9.0, scanpy 1.12, anndata 0.12.9, zarr 3.1.5, numpy 2.4.2 |
| conversion of Seurat objects | R with Seurat, SeuratDisk and Matrix |
| two plotting scripts (Figures S3B and S6) | PyMuPDF (`fitz`) in addition |

**Local change to ALLCools.** The CCA integration calls `SeuratIntegration.integrate(..., row_normalize=False)`. In ALLCools 1.0.23 the method `integrate` in `ALLCools/integration/seurat_class.py` normalises every row of the matrix that it corrects to unit length, whatever the value of `row_normalize`. The integrations of this section need an installation in which this normalisation is applied only when `row_normalize` is true, so that the principal components are corrected at their own scale. There is no patch file for this change; it is one condition in that method. Without the change the components lie on the unit sphere and the optimal-transport couplings differ.

**Keys.** The notebooks that write the text embeddings call the OpenAI API (`gpt-4-turbo` and `text-embedding-3-large`). Set `OPENAI_API_KEY`. No key is stored in the repository. No other script of this section needs a key.

## Locations and environment variables

- [`pipeline/env.sh`](../pipeline/env.sh) defines `DEVO_PAPER_REPO`, `DEVO_PAPER_DATA` (downloaded data, default `data/`) and `DEVO_PAPER_WORK` (intermediate files, checkpoints and predictions, default `work/`), and puts `code/` on `PYTHONPATH`. Every command of these pages is run from the repository root after `source pipeline/env.sh`. `DEVO_PKG` has no default.
- [`code/common/paths.py`](../code/common/paths.py) gives the same locations to the Python scripts, and in addition `source_data/` (tables that the plotting scripts read), `large_data/` (large inputs that are not in the repository, listed in `source_data/embryo/LARGE_FILES.tsv`) and `panels/` (output of the plotting scripts). [`code/common/style.py`](../code/common/style.py) holds the plotting style.
- [`pipeline/embryo/scoring/eval_paths.py`](../pipeline/embryo/scoring/eval_paths.py) holds every folder of the inference and scoring scripts.

The pipeline writes below `$DEVO_PAPER_WORK/embryo/`. The plotting scripts of `code/embryo/` read `source_data/embryo/`, which holds a copy of every final table. To draw a panel from a new run, copy the output table of the step to `source_data/embryo/` under the same name.

| what | path below `$DEVO_PAPER_WORK` |
|---|---|
| `datasets` folder of the Devo package (stage files, gene panel, embedding tables, stage tables, metadata tables) | `embryo/datasets/` |
| mouse E8.5b | `embryo/e85b/` |
| CCA integrations | `embryo/ot/allcools_integrations/pca-cca_rnF/integration_<s1>_<s2>.npz` |
| trajectory zarr stores (training and evaluation) | `embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr` |
| raw-count mirror of the zarr stores | `embryo/zarr_rawcount/` |
| normalisation of the latent model | `embryo/latent/basis_embryo_train.npz` |
| checkpoints | `embryo/checkpoints/<run_name>/model_step<NNNNNN>.pt` |
| predictions of the Devo models | `embryo/predictions/<run_name>/` (one-step and rollout), `.../t34/` (Tasks 3 and 4), `.../steer/` (Task 7) |
| predictions of the comparison methods | `baselines/predictions/<method>/` |
| links to all benchmark predictions | `embryo/pred_all/` |
| reference files from real cells | `embryo/scores/ref/` |
| score tables | `embryo/scores/{store,t12,t34,t56,t7,s3,s6,textgen,model_cache,ablation_scores}/` |

The Devo package reads its default embedding tables from `../datasets/` relative to the working directory. The training launcher therefore runs in `embryo/checkpoints/`. The notebooks of steps 1 to 3 of [atlases and gene panel](2_01_embryo_atlases_and_gene_panel.md) and of step 1 of [conditions and training data](2_03_embryo_conditions_and_training_data.md) are in [`pipeline/embryo/data_prep/notebook/`](../pipeline/embryo/data_prep/notebook/). They read and write `../datasets/` relative to the working directory and import `devo`; run them with the working directory `$DEVO_PAPER_WORK/embryo/notebook/` and with `$DEVO_PKG` on the python path.

## Conventions

**Runs.** A run name is `v2u_hoct_<arm>_s<seed>` with seed 42, 1 or 2. The 51 runs (17 arms, 3 seeds) are the rows of [`pipeline/embryo/configs/runs.tsv`](../pipeline/embryo/configs/runs.tsv). The model of the main figures is the arm `symdrop_latae200r5` (`v2u_hoct_symdrop_latae200r5_s42`, `_s1`, `_s2`); these pages call it the deployed model. Every analysis uses the checkpoint `model_step030000.pt`.

**Model registry.** [`pipeline/embryo/scoring/manifest.py`](../pipeline/embryo/scoring/manifest.py) lists every scored model: name, family (`devo`, `state`, `cellflow`, text generator), checkpoint, the `DEVO_*` variables of its inference, and the names of its prediction and score files. Every inference launcher and every scorer reads the model from this file. `python pipeline/embryo/scoring/manifest.py --models devo` prints the Devo models. [`pipeline/embryo/scoring/hoct_manifest.py`](../pipeline/embryo/scoring/hoct_manifest.py) groups the models into the bars of the ablation figures.

**Sampling settings.** A model is sampled with the settings of its training. The registry holds these variables per model and per kind of inference. For the deployed model they are `DEVO_LATENT=ae`, `DEVO_LATENT_K=200` and `DEVO_LATENT_BASIS=$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz`. Models that were trained with dropout of the stage text and of the stage coordinate u are sampled with u only for mouse (`DEVO_NO_TEXT_EMBED=1`) and with the stage text only for zebrafish (`DEVO_NO_U_EMBED=1`). All inference uses the stage tables of all time points (`stage_U_label_v2_alltime.tsv`, `GPT_embeddings_stage_alltime.tsv`). The sampler takes 100 Euler steps, and 50 in the steering inference.

**Random draws.** The sampler of the benchmark inference (pages 2_05, 2_13 and 2_14) has no seed. A new inference gives another draw of the same distribution, and its scores differ within the spread between draws. The steering inference (page 2_17) is seeded.

**Stages.** [`pipeline/embryo/inference/stages.py`](../pipeline/embryo/inference/stages.py) holds the stage names, the stage chains and the held-out stage pairs. Held-out mouse stages: E5.25, E6.75, E7.75, E8.25, E8.5a, E13.5. Held-out zebrafish stages: 4.8, 7, 8, 11 and 12 hours post fertilization (`hpf4.8` and so on). Three mouse cell types are withheld from all training targets: first heart field, forebrain/midbrain and hindbrain.

**Cell type key.** The Devo package stores the cell type label under the key `growth_factor`. File names and variables with `gf` or `growth_factor` therefore refer to cell type labels.

**Tasks.** Tasks 1 (mouse) and 2 (zebrafish): expression change at a held-out stage, one-step and rollout. Tasks 3 and 4: cell-type specificity and non-linear dynamics of the step E12.5 to E13.5. Tasks 5 (mouse) and 6 (zebrafish): cell-type transitions. Task 7: steering toward a specified fate.

**Prediction files.** A benchmark prediction is `pred_<tag>_<target stage>_unknown.npy` (cells x 1,925 genes, log1p of counts per 10,000). The tag is the model name for the mouse one-step task, with `_zebra` for zebrafish and `_rollout` for the rollout. Tasks 5, 6 and 7 use the model name without the prefix `v2u_`. [`pipeline/embryo/inference/model_space.py`](../pipeline/embryo/inference/model_space.py) converts an atlas matrix to the log-normalised space of the model.

**Floor at zero.** Generated values can be negative. Every score table is computed on the generated values as written (`DEVO_NO_CLIP_GEN=1`, set by the scoring launchers). The two generated pseudobulk tables of Figures 2D and 2E are computed with a floor at 0.

**Names of the comparison runs in tables.** STATE is the run `state_expr_nc_tgt_bal` (seeds: no suffix, `_s1`, `_s2`). CellFlow is `cf_gene_alnu_s{0,1,2}_it180000`. Their predictions come from the pages 2_07 to 2_11.

**One launcher for all scoring.** [`pipeline/embryo/scoring/run_eval.sh`](../pipeline/embryo/scoring/run_eval.sh) runs every CPU scoring step of the pages 2_05 to 2_19 in execution order. `STAGES="t7 cache" bash pipeline/embryo/scoring/run_eval.sh` runs a subset of `ref t12 t34 fig2de t7 t56 s3 textgen cache`. The inference steps need a GPU and are run before, one model at a time.

## Comparison methods: software

The comparison methods of the embryo benchmark ([Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md), [Linear sc and Linear bulk](2_08_baselines_linear.md), [CellFlow](2_09_baselines_cellflow.md), [STATE](2_10_baselines_state.md), [text-to-cell generators](2_11_baselines_text_generators.md)) are under `pipeline/baselines/`. The non-learned generators run in the Python environment of the Devo package (numpy, pandas, anndata, zarr, scipy, scikit-learn) and do not import the package. Each learned method has its own environment.

### Downloaded models

| Model | What it is | Source | Expected location |
|---|---|---|---|
| SE-600M | pretrained encoder of STATE: `se600m_epoch15.ckpt` (11.5 GB), `protein_embeddings.pt` (0.41 GB), `config.yaml`; used by STATE-embed | published by the Arc Institute under the name SE-600M; accession: see the data availability statement of the paper | `$DEVO_PAPER_DATA/state/SE-600M/` (variable `STATE_SE600M`) |
| C2S | `vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation` | Hugging Face model hub; revision not recorded | Hugging Face cache (downloaded at first use) |
| InstructCell | `zjunlp/InstructCell-chat` | Hugging Face model hub; revision not recorded | Hugging Face cache (downloaded at first use) |
| InstructCell repository | code and gene vocabulary `exp_log/gene_vocab.npy` (18,961 symbols) | https://github.com/zjunlp/InstructCell, commit b3ad68406600707c188b4122fb1efb37735a0289 | folder named by `INSTRUCTCELL_REPO` |

No token of the Hugging Face hub is stored in this repository. Set `HF_TOKEN` in the environment if the hub asks for one.

### Packages and local patches

| Environment | Packages | Local patch |
|---|---|---|
| CellFlow | cellflow-tools 0.0.10.dev2, installed from a checkout of github.com/theislab/cellflow at commit 76796ef5fdafc14b610f3d8516540ac2663cbfeb; python 3.12, jax 0.10.2, ott-jax 0.6.0, diffrax 0.7.2, flax 0.12.7, optax 0.2.8, equinox 0.13.8, anndata 0.13.0, numpy 2.4.6, pandas 3.0.3, scanpy 1.12, zarr 3.2.1, scikit-learn | [`pipeline/baselines/configs/cellflow_local_patch.diff`](../pipeline/baselines/configs/cellflow_local_patch.diff) (2 files). `training/_trainer.py`: the two random generators of training are seeded with `CF_TRAIN_SEED` (default 0; the unpatched package fixes both to 0), so that the three seeds differ in batch order and step noise and not only in the initialisation. `data/_dataloader.py`: the index list of every source and target distribution is computed once (speed only; the draws are the same). Without the patch `CF_TRAIN_SEED` is ignored without a message. |
| STATE | arc-state 0.11.2, installed with `pip install -e <checkout>` from github.com/ArcInstitute/state at commit da4178c930dc917dac6b56faf10a33e21bd8e905, then `pip install "torch==2.8.*" --index-url https://download.pytorch.org/whl/cu128`; python 3.12, torch 2.8.0+cu128, lightning 2.6.5, geomloss 0.3.1, pykeops 2.3, anndata 0.13.0, scanpy 1.12.2, numpy 2.4.6; CUDA toolkit 12.6 | [`pipeline/baselines/configs/state_local_patch.diff`](../pipeline/baselines/configs/state_local_patch.diff) (one file, `src/state/tx/utils/__init__.py`): `STATE_KEEP_ALL_CKPTS=1` adds a checkpoint callback that keeps every periodic checkpoint; `STATE_RESUME_EVERY=<n>` adds a rolling checkpoint for resuming (not used by the benchmark). The predictions use `final.ckpt`, which the unpatched package also writes, so the patch does not change the benchmark model. |
| STATE | cell-load 0.10.4 (PyPI), modified in place | [`pipeline/baselines/configs/cell_load_local_patch.diff`](../pipeline/baselines/configs/cell_load_local_patch.diff) (2 files). `data_modules/samplers.py`: `STATE_STEP_BALANCE=1` draws the order of the cell sets so that each species supplies one third of the steps (seeded by `seed + epoch`); required for STATE-expr. `dataset/_perturbation.py`: `STATE_MMAP=1` reads the obsm matrix from a memory-map file (a faster reader with a lower memory use; it does not select or change cells). The other switches of the patch (`STATE_INMEM`, `STATE_BATCHED_FETCH`, `STATE_BARCODE_NP`, `STATE_FAST_SAMPLER`) are not used by the benchmark. |
| C2S | cell2sentence 1.2.0, torch 2.6.0 (CUDA 12.4), transformers 4.44.2, accelerate 0.34.2, datasets 2.21.0, numpy 1.26.4, scanpy 1.11.5, anndata 0.11.4 | none |
| InstructCell | torch 2.0.0, transformers 4.33.3, numpy 1.26.4, scanpy 1.9.6, anndata 0.10.3 | none |
| optimal transport (step 5 of [Linear sc and Linear bulk](2_08_baselines_linear.md)) | the moscot and JAX environment of the optimal-transport step of the embryo data | none |

Apply a patch with `patch -p1 < <file>` in the root of the checkout (CellFlow, STATE) or in the folder that contains the installed `cell_load/` package (cell-load). The variables `CF_TRAIN_SEED`, `STATE_KEEP_ALL_CKPTS`, `STATE_STEP_BALANCE` and `STATE_MMAP` are read only by the patched packages.

### Locations and environment variables

All commands run from the repository root. A launcher sources [`pipeline/baselines/lib/paths.sh`](../pipeline/baselines/lib/paths.sh), which sources `pipeline/env.sh`; the Python scripts read the same locations from [`pipeline/baselines/lib/bpaths.py`](../pipeline/baselines/lib/bpaths.py). The STATE launchers also source [`pipeline/baselines/data_prep/state_env.sh`](../pipeline/baselines/data_prep/state_env.sh). Set a variable before the call to change its default. A launcher that makes several calls accepts `SUBMIT="srun ..."` to send each call to a scheduler.

| Variable | Default | Meaning |
|---|---|---|
| `CELLFLOW_PY` | `python` | Python of the CellFlow environment |
| `STATE_BIN` | empty (programs from `PATH`) | `bin/` folder of the STATE environment (`state`, `python`) |
| `STATE_SE600M` | `$DEVO_PAPER_DATA/state/SE-600M` | folder of the SE-600M files |
| `STATE_DATA_ROOT` | `$DEVO_PAPER_WORK/baselines/state_data` | data builds of STATE |
| `CUDA_PATH` | not set | CUDA toolkit to put on the library paths of the STATE launchers |
| `TG_DATA_PY`, `C2S_PY`, `IC_PY` | `python` | the three Python environments of the text generators |
| `INSTRUCTCELL_REPO` | none (required) | checkout of the InstructCell repository |
| `OT_PY`, `BL_PY` | `python` | Python of the moscot environment and of the other steps, for the Linear sc row of Tasks 3 and 4 |
| `BL_ZARR_DIR` | `$DEVO_PAPER_WORK/embryo/zarr` | training zarrs `devo_<species>_ot_alltime_data.zarr` |
| `BL_ATLAS_DIR` | `$DEVO_PAPER_WORK/embryo/datasets` | processed atlas `<species>_data/seurat_object_<stage>_processed.h5ad` |
| `BL_GF_EMB` | `$DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_growth_factor.tsv` | text embeddings of the cell type names |
| `BL_TEST_ZARR`, `BL_TEST_ZARR_ROLL` | `$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs`, `.../test_zarrs_rollout` | evaluation zarrs (2,500 source cells per test pair) and rollout zarrs |
| `BL_T34_DIR`, `BL_T7_DIR` | `$DEVO_PAPER_WORK/embryo/scores/t34`, `.../t7` | seed cells and real pseudobulk of Tasks 3 and 4; files of Task 7 |
| `BL_RAWCOUNT_ZARR_DIR` | `$DEVO_PAPER_WORK/embryo/zarr_rawcount` | raw-count training zarr (text generators) |
| `BL_OT_CODE`, `BL_OT_INTEGRATION_DIR` | `pipeline/embryo/data_prep`, `$DEVO_PAPER_WORK/embryo/ot/allcools_integrations/pca-cca_rnF` | coupling builder and integration files (Linear sc row of Tasks 3 and 4) |
| `BL_T7_CODE` | `pipeline/embryo/scoring/t7` | folder of `ladder_config.py` (source configurations of Task 7) |
| `DEVO_STAGE_U_PATH` | `pipeline/baselines/configs/stage_U_label_v2_alltime.tsv` | developmental coordinate U of every stage, the condition of CellFlow and STATE |

### Layout of the predictions

Everything is written under `$DEVO_PAPER_WORK/baselines/`: `predictions/<method>/`, `checkpoints/<run>/`, `state_data/`, `textgen/`, `logs/`. `<method>` is one of `cellflow`, `state`, `copy`, `resample`, `data_ceiling`, `mean_bulk`, `1nn_bulk`, `1nn_sc`, `linear_sc`, `linear_bulk`, `linear_bulk_sc`, `textgen`. A prediction of Tasks 1, 2, 5, 6 or of the rollout is a float32 array of cells x 1,925 genes in log1p units.

| Kind | File name |
|---|---|
| one step, mouse | `pred_<tag>_<target>_unknown.npy` |
| one step, zebrafish | `pred_<tag>_zebra_<target>_unknown.npy` |
| rollout, mouse | `pred_<tag>_rollout_<stage>_unknown.npy` (18 stages) |
| rollout, zebrafish | `pred_<tag>_zebra_rollout_<stage>_unknown.npy` (14 stages) |
| Tasks 3 and 4 | `<method>/t34/pred_<tag>_tde125_E13.5_unknown.npy` (12,000 cells), or an npz of pseudobulk means |
| Task 7 | `<method>/t7/pred_<tag>_<config>_<fate>.npy` (250 cells) |
| text generators | `textgen/<model>/generated_mouse_<model>.h5ad` |

The tags are the names that the scorers and the score cache read. Tags of the learned methods: `cf_<space>_alnu_s<seed>_it180000` (CellFlow; space = gene, pca, vae; seed = 0, 1, 2), `state_expr_nc_tgt_bal[_s1|_s2]` (STATE-expr) and `state_se_nc_tgt[_s1|_s2]` (STATE-embed). The tags of the other rows are in the Notes of the pages of these rows.
<!-- nav -->
[Contents](README.md) | Next: [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md)
