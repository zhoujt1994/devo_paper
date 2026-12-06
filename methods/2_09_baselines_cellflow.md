<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: Linear sc and Linear bulk](2_08_baselines_linear.md) | Next: [Comparison methods: STATE](2_10_baselines_state.md)
# Comparison methods: CellFlow

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** none on this page (the predictions of this page enter Figures 2B, 2C, 2F, S2, S3 and S4)

CellFlow is one of the two published perturbation models that the benchmark trains at the settings of Devo: the same cells, the same pairs of training stages, the same developmental coordinate and the same held-out stages and cell types. It is trained in three spaces: the 1,925 genes (CellFlow-gene), a PCA latent with 100 components (CellFlow-pca) and a VAE latent with 64 dimensions (CellFlow-vae). Each space has three seeds (0, 1, 2), which gives nine models. Figures 2B, 2C and 2F show CellFlow-gene; Figures S2 and S4 show the three spaces. The inputs are the training zarrs ([trajectories](2_02_embryo_ot_trajectories.md)), the table of the developmental coordinate ([condition tables](2_03_embryo_conditions_and_training_data.md)), the evaluation zarrs ([inference](2_05_embryo_benchmark_inference.md)) and the seed cells of Tasks 3 and 4 ([Tasks 3 and 4](2_14_celltype_specificity_scores.md)). Step 1 trains the models, step 2 reduces the size of the checkpoints, and step 3 writes every prediction. The predictions are scored on the pages of [Tasks 1 and 2](2_06_expression_change_scores.md), [Tasks 3 and 4](2_14_celltype_specificity_scores.md) and [Tasks 5 and 6](2_15_celltype_transitions.md).

Paths that start with `work/` are below `$DEVO_PAPER_WORK`. Set `CELLFLOW_PY` to the Python of the CellFlow environment. The versions and the local patch of CellFlow are listed on the [data and software page](2_00_data_and_software.md).

## Step 1. Train the nine models

`run_cf_alnu_grid.sh` calls `run_cf_ablate.sh` once per space and seed. One flow-matching model (solver `otfm`) is trained on the training frames of mouse, zebrafish and human. Every ordered pair of training frames (i, j) with j > i of one species is one transition (78 for mouse, 45 for zebrafish, 3 for human). Source and target are all unique cells of the two frames and are not paired cell by cell. The condition is the cross-species coordinate U of the target frame (`BASE_SHARED_U=1`) and a one-hot species code. Each species supplies one third of the training steps (`CF_BALANCED=1`). Cells of the three held-out mouse cell types are removed from the target side. Training runs 300,000 iterations at batch size 1,024 with one checkpoint every 60,000 iterations; the paper uses the checkpoint at 180,000 iterations.

| Setting | CellFlow-gene | CellFlow-pca | CellFlow-vae |
|---|---|---|---|
| Training script | `cellflow_xspecies.py` | `cellflow_pca.py` | `cellflow_vae.py` |
| Space | 1,925 genes | 100 components; centred PCA (`random_state=0`) fitted on the training matrix before training | latent size 64; MLP VAE trained on the z-scored training matrix before the flow training (15,000 steps, `PRNGKey(0)`) |
| Hidden and decoder layers | (1024, 1024) | (512, 512) | (512, 512) |
| Condition embedding | 256 | 256 | 256 |
| File of the projection | none | `<run>_PCABASIS.pkl` | `<run>_VAEPARAMS.pkl` |

`CF_SEED` (parameter initialisation) and `CF_TRAIN_SEED` (batch order and step noise) are both set to the seed of the model. `CF_TRAIN_SEED` is read only by the patched CellFlow; without the patch the three seeds see the same batch sequence.

```bash
bash pipeline/baselines/training/run_cf_alnu_grid.sh
# one model:   SPACES=gene SEEDS=0 bash pipeline/baselines/training/run_cf_alnu_grid.sh
# scheduler:   SUBMIT="srun --gres=gpu:1 -c 12 --mem=200G -t 8:00:00" bash pipeline/baselines/training/run_cf_alnu_grid.sh
```

- **Inputs:** `work/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr` (training frames; 2,216,471 rows of training pairs); [`pipeline/baselines/configs/stage_U_label_v2_alltime.tsv`](../pipeline/baselines/configs/stage_U_label_v2_alltime.tsv); processed mouse atlas (for two probes that are printed during training)
- **Outputs:** `work/baselines/checkpoints/cellflow_<space>_abl_aln_u_s<seed>/checkpoint/sweep/cf_<space>_abl_aln_u_s<seed>_it<N>_CellFlow.pkl` for N = 60000, 120000, 180000, 240000, 300000; in `checkpoint/`: `cf_<space>_abl_aln_u_s<seed>_PCABASIS.pkl` (pca), `..._VAEPARAMS.pkl` (vae)
- **Scripts:** [`pipeline/baselines/training/run_cf_alnu_grid.sh`](../pipeline/baselines/training/run_cf_alnu_grid.sh), [`pipeline/baselines/training/run_cf_ablate.sh`](../pipeline/baselines/training/run_cf_ablate.sh), [`pipeline/baselines/training/cellflow_xspecies.py`](../pipeline/baselines/training/cellflow_xspecies.py), [`pipeline/baselines/training/cellflow_pca.py`](../pipeline/baselines/training/cellflow_pca.py), [`pipeline/baselines/training/cellflow_vae.py`](../pipeline/baselines/training/cellflow_vae.py); helper modules [`lib/paths.sh`](../pipeline/baselines/lib/paths.sh), [`lib/bpaths.py`](../pipeline/baselines/lib/bpaths.py), [`lib/baseline_data.py`](../pipeline/baselines/lib/baseline_data.py) (readers of the training zarr and of the atlas), [`lib/baseline_cond.py`](../pipeline/baselines/lib/baseline_cond.py) (time condition), [`lib/cf_balanced_sampler.py`](../pipeline/baselines/lib/cf_balanced_sampler.py) (species balance), [`lib/cellflow_vae_defs.py`](../pipeline/baselines/lib/cellflow_vae_defs.py) (VAE class)
- **Resources:** 1 GPU, 12 CPUs, 200 GB of memory requested, 8 h limit per model; the gene model runs 60,000 iterations in 686 s. CellFlow has no resume path: an interrupted run starts again from iteration 0.

## Step 2. Remove the training matrix from the checkpoints (optional)

`CellFlow.save` stores the training cells inside each checkpoint, which makes one checkpoint of the gene model about 16 GB. `strip_cf_checkpoint.py` replaces every array larger than 50 MB by an empty array of the same width and data type. Inference passes its own cells to `predict` and does not read these arrays, so the predictions of step 3 do not depend on this step. The step only saves disk space.

```bash
python pipeline/baselines/training/strip_cf_checkpoint.py <checkpoint.pkl> --inplace
```

- **Inputs:** a checkpoint of step 1
- **Outputs:** the same file without the training cells (without `--inplace`: `<prefix>_CellFlow_stripped.pkl`)
- **Scripts:** [`pipeline/baselines/training/strip_cf_checkpoint.py`](../pipeline/baselines/training/strip_cf_checkpoint.py)

## Step 3. Write every CellFlow prediction of the benchmark

`run_cf_benchmark_infer.sh` makes five calls for each of the nine models (45 calls). Every call uses the checkpoint at 180,000 iterations, the condition of training (`BASE_SHARED_U=1`), no clip of the decoded values at 0 (`CF_NO_CLIP=1`) and the full adaptive ODE solve (`max_steps` 4,096, `throw=True`, so that an unfinished solve raises an error). A latent model encodes the source cells and decodes the prediction with the PCA basis or the VAE of its own training run.

| Call (`KINDS`) | What it predicts | Script |
|---|---|---|
| `mouse` | one step on the six mouse test pairs; source = frame 0 of each evaluation zarr (2,500 cells) | `run_cf_arm_infer.sh`, `cellflow_mouse_zarr_infer.py` |
| `zebra` | one step on the five zebrafish test pairs | `cellflow_t3b_infer.py <space> zebra` |
| `rollmouse` | chained rollout from the real cells of the first mouse stage, 18 steps | `rollout_baseline.py <tag> mouse` |
| `rollzebra` | chained rollout for zebrafish, 14 steps | `rollout_baseline.py <tag> zebrafish` |
| `t34` | one step from the 12,000 real E12.5 seed cells to E13.5 | `cellflow_t3b_infer.py <space> t3b` |

In a rollout the prediction of one step is the source of the next step. Each step is clamped to [0, 14] before it is saved and fed back.

```bash
bash pipeline/baselines/inference/run_cf_benchmark_infer.sh
# a subset:    KINDS="mouse zebra" SPACES=gene SEEDS=0 bash pipeline/baselines/inference/run_cf_benchmark_infer.sh
# scheduler:   SUBMIT="srun --gres=gpu:1 -c 8 --mem=64G -t 1:30:00" bash pipeline/baselines/inference/run_cf_benchmark_infer.sh
```

- **Inputs:** the checkpoints of step 1 and, for pca and vae, the projection files of the same runs; `work/embryo/scores/ref/test_zarrs/`; `work/embryo/scores/ref/test_zarrs_rollout/`; `work/embryo/scores/t34/seed_t34_e125_exact.npz`
- **Outputs:** in `work/baselines/predictions/cellflow/`, with `<tag>` = `cf_<space>_alnu_s<seed>_it180000`: `pred_<tag>_<target>_unknown.npy` (6 files), `pred_<tag>_zebra_<target>_unknown.npy` (5), `pred_<tag>_rollout_<stage>_unknown.npy` (18), `pred_<tag>_zebra_rollout_<stage>_unknown.npy` (14), each 2,500 cells x 1,925 genes; `t34/pred_<tag>_tde125_E13.5_unknown.npy` (12,000 cells)
- **Scripts:** [`pipeline/baselines/inference/run_cf_benchmark_infer.sh`](../pipeline/baselines/inference/run_cf_benchmark_infer.sh), [`pipeline/baselines/inference/run_cf_arm_infer.sh`](../pipeline/baselines/inference/run_cf_arm_infer.sh), [`pipeline/baselines/inference/cellflow_mouse_zarr_infer.py`](../pipeline/baselines/inference/cellflow_mouse_zarr_infer.py), [`pipeline/baselines/inference/cellflow_t3b_infer.py`](../pipeline/baselines/inference/cellflow_t3b_infer.py), [`pipeline/baselines/inference/rollout_baseline.py`](../pipeline/baselines/inference/rollout_baseline.py); helper module [`lib/cf_projection.py`](../pipeline/baselines/lib/cf_projection.py) (encode and decode of the latent models)
- **Resources:** 1 GPU, 8 CPUs, 64 GB of memory requested; 19 s to 5 min per call

## Notes

- The solver limit matters. `predict` of CellFlow passes `max_steps` and `throw` to the ODE solver. With a small `max_steps` and `throw=False`, the adaptive solve stops early and returns the state that it reached, without an error; for these models this is a small part of the path from source to target. All inference scripts of step 3 use 4,096 steps and `throw=True`. The two probes that the training scripts print during training use a truncated solve (`max_steps=20`); they only select the file `_BEST_CellFlow.pkl`, which step 3 does not read.
- The projection of a latent model belongs to its checkpoint. A PCA basis or a VAE of another run gives a gene matrix of the right shape and wrong values, without an error. Each log of step 3 prints the projection file that it loaded.
- Row i of a one-step prediction descends from row i of the evaluation zarr. Tasks 5 and 6 need this row correspondence.
- Options that the paper does not use: `ARMS="u cond"` in step 1 and `CF_ARMKIND=cond` in step 3 (models that also receive the source time and the time difference, `BASE_SRC_COND=1`), `CF_TUTORIAL_ARCH=1` (the architecture of a CellFlow tutorial), `CF_ITER` (another checkpoint), `ROLL_NO_CLAMP=1`, and `LONGJUMP=1` of `rollout_baseline.py` (one step from the first to the last stage). The training scripts also keep switches for organoid data (`CF_ORGANOID`, `CF_LOO_HELD`), which this page does not use.
- `rollout_baseline.py` also runs the rollout of STATE (step 7 of [STATE](2_10_baselines_state.md)).
<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: Linear sc and Linear bulk](2_08_baselines_linear.md) | Next: [Comparison methods: STATE](2_10_baselines_state.md)
