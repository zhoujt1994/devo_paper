<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: CellFlow](2_09_baselines_cellflow.md) | Next: [Comparison methods: text-to-cell generators (Cell2Sentence and InstructCell)](2_11_baselines_text_generators.md)
# Comparison methods: STATE

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** none on this page (the predictions of this page enter Figures 2B, 2C, 2F, S2, S3 and S4)

STATE is the second published perturbation model of the benchmark. It is trained on the same cells and the same pairs of training stages as Devo and CellFlow, and a transition is treated as a perturbation: the cells of the source stage are the control cells and the target stage is the perturbation label. Two models are trained. STATE-expr reads and predicts the 1,925 genes (`embed_key=X_hvg`). STATE-embed reads the embedding of the pretrained SE-600M encoder (2,058 dimensions, `embed_key=X_se`) and predicts the 1,925 genes with a decoder that is trained together with the transition model. Each model has three seeds (42, 1, 2). The inputs are the training zarrs ([trajectories](2_02_embryo_ot_trajectories.md)), the evaluation zarrs ([inference](2_05_embryo_benchmark_inference.md)) and the seed cells of Tasks 3 and 4 ([Tasks 3 and 4](2_14_celltype_specificity_scores.md)). Steps 1 to 4 prepare the data, step 5 trains the six models, and steps 6 and 7 write the predictions. The predictions are scored on the pages of [Tasks 1 and 2](2_06_expression_change_scores.md), [Tasks 3 and 4](2_14_celltype_specificity_scores.md) and [Tasks 5 and 6](2_15_celltype_transitions.md).

Paths that start with `work/` are below `$DEVO_PAPER_WORK`; `state_data/` is `work/baselines/state_data/` (`STATE_DATA_ROOT`). Set `STATE_BIN` to the `bin/` folder of the STATE environment before any step. The versions, the two local patches and the SE-600M files are listed on the [data and software page](2_00_data_and_software.md). Steps 2 and 4 are needed for STATE-embed only.

| Model | Run names (also the tags of the predictions) | Data build | `embed_key` | Species balance |
|---|---|---|---|---|
| STATE-expr | `state_expr_nc_tgt_bal`, `state_expr_nc_tgt_bal_s1`, `state_expr_nc_tgt_bal_s2` | `state_expr_nc_tgt` | `X_hvg` | `STATE_STEP_BALANCE=1`: each species supplies one third of the training steps |
| STATE-embed | `state_se_nc_tgt`, `state_se_nc_tgt_s1`, `state_se_nc_tgt_s2` | `state_se_nc_tgt` | `X_se` | not set (share of the steps without it, measured on the expr build that holds the same rows: mouse 74.9%, zebrafish 19.8%, human 5.3%) |

## Step 1. Build the training h5ads from the training zarrs

`make_state_xsp.py` reads the unique cells of every training frame of the three training zarrs and writes one row per cell and transition. In a transition, the cells of the source frame are control rows and the cells of the target frame carry the label `to_<target stage>`; the batch column holds the species. Cells of the three held-out mouse cell types are removed on the target side. The launcher makes two builds. The adjacent build (`at`) has the pairs of consecutive training frames (427,517 rows, 249,215 unique cells) and is the input of the encoder in step 2. The build `rp` has every ordered pair (i, j) with j > i (2,216,471 rows: mouse 1,647,696, zebrafish 448,785, human 119,990) and is the training data.

```bash
bash pipeline/baselines/data_prep/run_state_xsp.sh        # BUILD=at | rp | both (default)
```

- **Inputs:** `work/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr`; `work/embryo/datasets/mouse_data/` (gene names)
- **Outputs:** `state_data/state_xsp_at/` and `state_data/state_xsp_rp/`, each with `data/dev.h5ad`, `pert_features.pt`, `config.toml`, `infer/`
- **Scripts:** [`pipeline/baselines/data_prep/run_state_xsp.sh`](../pipeline/baselines/data_prep/run_state_xsp.sh), [`pipeline/baselines/data_prep/make_state_xsp.py`](../pipeline/baselines/data_prep/make_state_xsp.py); helper modules [`data_prep/state_env.sh`](../pipeline/baselines/data_prep/state_env.sh) (STATE locations and programs; it sources [`lib/paths.sh`](../pipeline/baselines/lib/paths.sh)), [`lib/bpaths.py`](../pipeline/baselines/lib/bpaths.py), [`lib/baseline_data.py`](../pipeline/baselines/lib/baseline_data.py), [`lib/baseline_cond.py`](../pipeline/baselines/lib/baseline_cond.py)
- **Resources:** CPU; the build `rp` takes 12 min and 49 GB

## Step 2. Embed the training cells with SE-600M (STATE-embed)

`run_se_at.sh` writes the encoder input of the adjacent build (`make_state_se.py`: expm1 of the log-normalised expression as pseudo-counts) and adds `obsm['X_se']` with `state emb transform`. The encoder is pretrained and frozen. The batch size is fixed at 128 in every embedding step of this page, because the embeddings depend on the batch size (cosine 0.9975 per cell between batch sizes). `run_se_rp_reuse.sh` then builds the `rp` data in SE space without a second embedding. The build `rp` holds the same 249,215 unique cells, so `make_state_se_reuse.py` attaches the embeddings by an exact match of the expression vector and stops if one row has no match. `fix_var_index.py` restores the gene index that the encoder rewrote.

```bash
bash pipeline/baselines/data_prep/run_se_at.sh
bash pipeline/baselines/data_prep/run_se_rp_reuse.sh
```

- **Inputs:** `state_data/state_xsp_at/`, `state_data/state_xsp_rp/`; `$DEVO_PAPER_DATA/state/SE-600M/` (`STATE_SE600M`)
- **Outputs:** `state_data/state_se_at/data/dev.h5ad` (427,517 rows) and `state_data/state_se_rp/data/dev.h5ad` (2,216,471 rows), each with `obsm['X_se']` (2,058 dimensions) and `obsm['X_hvg']`
- **Scripts:** [`pipeline/baselines/data_prep/run_se_at.sh`](../pipeline/baselines/data_prep/run_se_at.sh), [`pipeline/baselines/data_prep/make_state_se.py`](../pipeline/baselines/data_prep/make_state_se.py), [`pipeline/baselines/data_prep/run_se_rp_reuse.sh`](../pipeline/baselines/data_prep/run_se_rp_reuse.sh), [`pipeline/baselines/data_prep/make_state_se_reuse.py`](../pipeline/baselines/data_prep/make_state_se_reuse.py), [`pipeline/baselines/data_prep/fix_var_index.py`](../pipeline/baselines/data_prep/fix_var_index.py)
- **Resources:** embedding: 1 GPU, 8 CPUs, 200 GB of memory requested; attachment: CPU, 4 min and 91 GB

## Step 3. Write the condition of the benchmark models

`state_recondition.py` copies an `rp` build and writes its perturbation features. The expression matrix and the row order do not change. The label of a transition stays `to_<target stage>`, and its feature is one number: the cross-species developmental coordinate U of the target stage (`STATE_COND_MODE=tgt`, `BASE_SHARED_U=1`). Control rows keep a zero feature. The script adds the labels of the held-out mouse targets and of every zebrafish and human stage, 48 entries in total, so that inference can ask for stages that were not training targets. It writes `config.toml` without a validation split.

```bash
STV=expr bash pipeline/baselines/data_prep/run_state_recond.sh
STV=se   bash pipeline/baselines/data_prep/run_state_recond.sh
```

- **Inputs:** `state_data/state_xsp_rp/` (expr) or `state_data/state_se_rp/` (se); the training zarrs (stage names); [`pipeline/baselines/configs/stage_U_label_v2_alltime.tsv`](../pipeline/baselines/configs/stage_U_label_v2_alltime.tsv)
- **Outputs:** `state_data/state_expr_nc_tgt/data/` and `state_data/state_se_nc_tgt/data/`, each with `dev.h5ad`, `pert_features.pt`, `config.toml`
- **Scripts:** [`pipeline/baselines/data_prep/run_state_recond.sh`](../pipeline/baselines/data_prep/run_state_recond.sh), [`pipeline/baselines/data_prep/state_recondition.py`](../pipeline/baselines/data_prep/state_recondition.py)
- **Resources:** CPU, 1.4 GB, below 1 min

## Step 4. Embed the source cells of the evaluation with SE-600M (STATE-embed)

STATE-embed needs the embedding of every cell that it predicts from. `run_se_eval_at.sh` writes frame 0 of the 11 evaluation zarrs as h5ads (`make_se_eval_h5ads.py`), embeds them in one call and splits the result back; it checks that the row order of each zarr is kept. `make_se_t3b_seed.sh` does the same for the 12,000 seed cells of Tasks 3 and 4. Run the first script before the second: it expects exactly 11 files in the output folder.

```bash
bash pipeline/baselines/data_prep/run_se_eval_at.sh
bash pipeline/baselines/data_prep/make_se_t3b_seed.sh
```

- **Inputs:** `work/embryo/scores/ref/test_zarrs/`; `work/embryo/scores/t34/seed_t34_e125_exact.npz`; `work/embryo/datasets/mouse_data/` (gene names); the SE-600M folder
- **Outputs:** `state_data/se_eval/<source>_<target>.h5ad` (6 mouse pairs), `zebrafish_<source>_<target>.h5ad` (5 pairs), 2,500 cells each; `state_data/se_eval/_t3b_seed.h5ad` (12,000 cells); each with `obsm['X_se']` and `obsm['X_hvg']`
- **Scripts:** [`pipeline/baselines/data_prep/run_se_eval_at.sh`](../pipeline/baselines/data_prep/run_se_eval_at.sh), [`pipeline/baselines/data_prep/make_se_eval_h5ads.py`](../pipeline/baselines/data_prep/make_se_eval_h5ads.py), [`pipeline/baselines/data_prep/make_se_t3b_seed.sh`](../pipeline/baselines/data_prep/make_se_t3b_seed.sh); helper module [`lib/atlas_io.py`](../pipeline/baselines/lib/atlas_io.py)
- **Resources:** 1 GPU, 8 CPUs, 96 GB of memory requested per script

## Step 5. Train the six models

`run_state_train.sh` first writes a memory-map copy of the input matrices (`prebuild_obsm_mmap.py`) and then calls `state tx train`. The architecture is the default of STATE (cell set length 512, batch size 16) with one change: `batch_encoder=true`, so that the model receives the species. Training runs 48,000 steps with a checkpoint every 4,800 steps and no validation split. The predictions use `final.ckpt`, the last iterate. `STATE_MMAP`, `STATE_KEEP_ALL_CKPTS` and `STATE_STEP_BALANCE` are read only by the patched packages. Without the patches they are ignored without a message, and STATE-expr is then trained without the species balance.

```bash
STATE_DATA=state_expr_nc_tgt STATE_ARM=state_expr_nc_tgt_bal    STSEED=42 STATE_STEP_BALANCE=1 bash pipeline/baselines/training/run_state_train.sh
STATE_DATA=state_expr_nc_tgt STATE_ARM=state_expr_nc_tgt_bal_s1 STSEED=1  STATE_STEP_BALANCE=1 bash pipeline/baselines/training/run_state_train.sh
STATE_DATA=state_expr_nc_tgt STATE_ARM=state_expr_nc_tgt_bal_s2 STSEED=2  STATE_STEP_BALANCE=1 bash pipeline/baselines/training/run_state_train.sh
STATE_DATA=state_se_nc_tgt   STATE_ARM=state_se_nc_tgt          STSEED=42 STEK=X_se bash pipeline/baselines/training/run_state_train.sh
STATE_DATA=state_se_nc_tgt   STATE_ARM=state_se_nc_tgt_s1       STSEED=1  STEK=X_se bash pipeline/baselines/training/run_state_train.sh
STATE_DATA=state_se_nc_tgt   STATE_ARM=state_se_nc_tgt_s2       STSEED=2  STEK=X_se bash pipeline/baselines/training/run_state_train.sh
```

- **Inputs:** `state_data/<build>/data/` of step 3
- **Outputs:** `work/baselines/checkpoints/<run name>/run/`: `config.yaml`, `pert_onehot_map.pt`, `batch_onehot_map.torch`, `checkpoints/step0004800.ckpt` to `step0048000.ckpt`, `checkpoints/final.ckpt`
- **Scripts:** [`pipeline/baselines/training/run_state_train.sh`](../pipeline/baselines/training/run_state_train.sh), [`pipeline/baselines/data_prep/prebuild_obsm_mmap.py`](../pipeline/baselines/data_prep/prebuild_obsm_mmap.py)
- **Resources:** 1 GPU, 96 GB of memory requested. STATE-expr: 1 h 45 min to 2 h 02 min, peak memory 21 to 37 GB. STATE-embed: about 2 h, peak memory 61 to 65 GB. An interrupted run continues from its newest step checkpoint when the launcher is called again.

## Step 6. Write the one-step predictions

`state_aligned_infer.py` gives the source cells to the model as control cells, in row order and in consecutive windows, so that row i of the prediction descends from row i of the source. The command `state tx infer` is not used for two reasons. On these inputs every cell carries a target label, so the command finds no control cell and returns its input. It also draws control cells at random, which removes the row correspondence that Tasks 5 and 6 need. `KIND=mouse` predicts the six mouse test pairs, `KIND=zebra` the five zebrafish test pairs, and `KIND=e125` the step from the 12,000 E12.5 seed cells to E13.5 (Tasks 3 and 4). Values are clipped to [0, 14].

```bash
# for each of the six run names, with its build and embed key (table at the top of the page):
for KIND in mouse zebra e125; do
  STATE_PRED_TAG=state_expr_nc_tgt_bal STATE_DATA=state_expr_nc_tgt EMBED_KEY=X_hvg KIND=$KIND bash pipeline/baselines/inference/run_state_infer.sh
  STATE_PRED_TAG=state_se_nc_tgt       STATE_DATA=state_se_nc_tgt   EMBED_KEY=X_se  KIND=$KIND bash pipeline/baselines/inference/run_state_infer.sh
done
```

- **Inputs:** the run folder of step 5; `state_data/<build>/data/pert_features.pt`; `work/embryo/scores/ref/test_zarrs/`; `work/embryo/scores/t34/seed_t34_e125_exact.npz`; for `X_se` the files of step 4
- **Outputs:** in `work/baselines/predictions/state/`: `pred_<run name>_<target>_unknown.npy` (6 files), `pred_<run name>_zebra_<target>_unknown.npy` (5), each 2,500 cells x 1,925 genes; `t34/pred_<run name>_tde125_E13.5_unknown.npy` (12,000 cells)
- **Scripts:** [`pipeline/baselines/inference/run_state_infer.sh`](../pipeline/baselines/inference/run_state_infer.sh), [`pipeline/baselines/inference/state_aligned_infer.py`](../pipeline/baselines/inference/state_aligned_infer.py)
- **Resources:** 20 s to 3 min per call; a CPU node is sufficient (200 GB of memory requested for `KIND=e125` of STATE-embed)

## Step 7. Write the rollout predictions

`run_state_rollout.sh` calls `rollout_baseline.py`, which imports the prediction function of step 6. The chain starts from the real cells of the first stage of the rollout zarr, and the prediction of one step is the source of the next step (18 steps for mouse, 14 for zebrafish). STATE-embed emits genes and reads embeddings, so each prediction is embedded again with the frozen SE-600M encoder before the next step (batch size 128).

```bash
# for each of the six run names:
for SPECIES in mouse zebrafish; do
  MODEL_NAME=state_expr_nc_tgt_bal STATE_DATA=state_expr_nc_tgt EMBED_KEY=X_hvg SPECIES=$SPECIES bash pipeline/baselines/inference/run_state_rollout.sh
  MODEL_NAME=state_se_nc_tgt       STATE_DATA=state_se_nc_tgt   EMBED_KEY=X_se  SPECIES=$SPECIES bash pipeline/baselines/inference/run_state_rollout.sh
done
```

- **Inputs:** the run folder of step 5; `state_data/<build>/data/pert_features.pt`; `work/embryo/scores/ref/test_zarrs_rollout/`; for `X_se` the SE-600M folder
- **Outputs:** `work/baselines/predictions/state/pred_<run name>_rollout_<stage>_unknown.npy` (18 mouse stages), `pred_<run name>_zebra_rollout_<stage>_unknown.npy` (14 zebrafish stages)
- **Scripts:** [`pipeline/baselines/inference/run_state_rollout.sh`](../pipeline/baselines/inference/run_state_rollout.sh), [`pipeline/baselines/inference/rollout_baseline.py`](../pipeline/baselines/inference/rollout_baseline.py), [`pipeline/baselines/inference/state_aligned_infer.py`](../pipeline/baselines/inference/state_aligned_infer.py)
- **Resources:** 1 GPU. STATE-expr: 20 s to 1 min 37 s per run and species. STATE-embed: about 1 h per run and species, because each step starts the encoder in a new process (`SE_INPROC=1` keeps one encoder in memory; the paper uses the default 0).

## Notes

- Which output of the model is read depends on the configuration, and the launchers of steps 6 and 7 set it from `EMBED_KEY`. For `X_hvg` the latent space of the model is the gene space and the gene decoder is not trained, so the latent prediction is read (`STATE_USE_LATENT=1`). For `X_se` the decoded output is read.
- `state_recondition.py` prints two lines that do not apply to the setting of this page: "(7-dim)" (the feature has one dimension) and "COLLISIONS PRESENT" (one stage under two labels has the same coordinate by construction).
- Options that the paper does not use: `STATE_COND_MODE=src` (the feature also holds the coordinate of the source stage and the difference), `STATE_FEAT=fourier`, `STSTEPS`, `STBATCH`, `STATE_CKPT` (another checkpoint), and the switch `STATE_ORGANOID` of `make_state_xsp.py` for organoid data.
- Set `CUDA_PATH` when the STATE environment needs the CUDA toolkit on the library paths (pykeops compiles its kernels at first use); `state_env.sh` then exports the paths.
<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: CellFlow](2_09_baselines_cellflow.md) | Next: [Comparison methods: text-to-cell generators (Cell2Sentence and InstructCell)](2_11_baselines_text_generators.md)
