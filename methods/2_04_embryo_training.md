<!-- nav -->
[Contents](README.md) | Previous: [Embryo model: condition tables and training data](2_03_embryo_conditions_and_training_data.md) | Next: [Benchmark at held-out stages: inference of the Devo models](2_05_embryo_benchmark_inference.md)
# Embryo model: training of the deployed model and of the ablation arms

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."; "To test the design choices described above, we performed ablations ..."  
**Figures:** 2A (schematic); the runs behind 2B to 2I and S2 to S8

One launcher trains every embryo model of the paper: the deployed model of the main figures and the arms of the component ablation, each with three seeds (51 runs). The inputs are the trajectory zarr stores of [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md) (step 2) and the tables of [Embryo model: condition tables and training data](2_03_embryo_conditions_and_training_data.md). The output is one checkpoint per run. Inference and scoring start from these checkpoints ([Benchmark inference](2_05_embryo_benchmark_inference.md) and the pages after it); the ablation is scored and drawn in [Component ablation](2_19_ablation.md). The organoid, morphogen, zebrafish knockout and spatial sections start from the deployed checkpoint.

## Step 1. Train the 51 runs

`train_arm.sh <run_name>` looks the run up in [`runs.tsv`](../pipeline/embryo/configs/runs.tsv) (run name, arm, seed, checkpoint interval, extra environment variables), turns the arm into arguments and `DEVO_*` variables, and calls `train_otv4_ar.py`, which calls the training loop of the Devo package.

Settings of every run: conditional flow matching; source conditioning `isolated`; source and target stage drawn at random positions of a trajectory (`--random_frame_pairs true`); conditioning on the difference of u between target and source (Delta-u); moment loss weight 1.0; learning rate 1e-4, annealed linearly to zero; batch size 512; 30,000 steps; species mixing weights zebrafish 0.33, mouse 0.34, human 0.33; training stages only (`DEVO_TRAIN_SPLIT_ONLY=1`); mouse E8.5b excluded (`DEVO_EXCLUDE_STAGES`); pairs whose target is one of the three withheld mouse cell types removed (`DEVO_HELDOUT_CT=1`). An arm changes only the settings of its row:

| arm (`v2u_hoct_<arm>_s<seed>`) | bar in Figures S7 and S8 | setting that differs from the arm `ctrl` |
|---|---|---|
| `ctrl` | reference model | none |
| `symdrop_latae200r5` | reported model (latent space) | stage text and u each withheld with probability 0.3 (`DEVO_P_STAGE_TEXT_DROP`, `DEVO_P_STAGE_U_DROP`); latent autoencoder with 200 dimensions and reconstruction weight 5.0 (`DEVO_LATENT=ae`, `DEVO_LATENT_K=200`, `DEVO_LATENT_REC=5.0`, `DEVO_LATENT_BASIS`) |
| `symdrop` | stage and u dropout | stage text and u each withheld with probability 0.3 |
| `sym_srcdropk` | dropout + source dropout | as `symdrop`, and `--p_source_drop_known 0.5` |
| `srcdropk` | source dropout (labeled) | `--p_source_drop_known 0.5`: the source is withheld for half of the rows with a known cell type |
| `notext` | no stage text | `DEVO_NO_TEXT_EMBED=1` |
| `stage1h` | stage one-hot | `DEVO_STAGE_EMBED_PATH` = one-hot stage table |
| `species1h` | species one-hot | `DEVO_SPECIES_EMBED_PATH` = one-hot species table |
| `gf1h` | cell-type label one-hot | `DEVO_GF_EMBED_PATH` = one-hot cell type table |
| `nou` | no u | `DEVO_NO_U_EMBED=1` |
| `nodu` | no delta-u | `--delta_u_cond false` |
| `nomom` | no moment loss | `--lambda_moment 0.0` |
| `legacy` | legacy source conditioning | `--source_cond_mode legacy` |
| `ssrep` | scheduled sampling | `--scheduled_sampling true --ss_repredict_source true` |
| `zinb_ctrl_fx` | ZINB loss | `--data otv4_alltime_rawcount --lambda_zinb 0.1` (raw-count zarr stores) |
| `diff` | diffusion | `--flow_matching false` |
| `noot` | no OT coupling | `--shuffle_targets true`: targets permuted within the batch |

The bar "ZINB output mean" of the ablation figures has no training run: it is the arm `zinb_ctrl_fx` sampled with `DEVO_ZINB_EMIT=mean` at inference.

```bash
export DEVO_PKG=/path/to/devo            # checkout of the Devo package, its Python environment active
bash pipeline/embryo/training/train_arm.sh v2u_hoct_symdrop_latae200r5_s42     # any run name of runs.tsv
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/zarr/` (arm `zinb_ctrl_fx`: `zarr_rawcount/`); the stage, embedding and one-hot tables in `$DEVO_PAPER_WORK/embryo/datasets/`; `$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz` (deployed runs)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/checkpoints/<run_name>/model_step<NNNNNN>.pt`; every analysis uses `model_step030000.pt`
- **Scripts:** [`pipeline/embryo/training/train_arm.sh`](../pipeline/embryo/training/train_arm.sh), [`pipeline/embryo/training/train_otv4_ar.py`](../pipeline/embryo/training/train_otv4_ar.py), [`pipeline/embryo/configs/runs.tsv`](../pipeline/embryo/configs/runs.tsv)
- **Resources:** 1 GPU, 8 CPUs, 64 GB requested (48 GB for the ZINB runs); 1 h 09 min to 1 h 23 min per run. A GPU with 20 GB of memory was not sufficient for three of the runs.

## Notes

- The launcher runs in `$DEVO_PAPER_WORK/embryo/checkpoints/`, because the Devo package reads its default embedding tables from `../datasets/` relative to the working directory.
- If a checkpoint of the run exists, the training script resumes from the latest one. The runs of the paper ran from step 0 to step 30,000 without a resume.
- The score cache of [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md) also holds two untrained models (`Null (random init, gene)`, `Null (random init, latent)`). Their checkpoints are `model_step000000.pt` of the runs `v2u_hoct_symdrop_init_s42` and `v2u_hoct_symdrop_latae200r5_init_s42`. These runs are not in `runs.tsv`, and no launcher of this repository writes them.
- `train_otv4_ar.py` keeps the two embryo data variants only (`otv4_alltime`, `otv4_alltime_rawcount`).
<!-- nav -->
[Contents](README.md) | Previous: [Embryo model: condition tables and training data](2_03_embryo_conditions_and_training_data.md) | Next: [Benchmark at held-out stages: inference of the Devo models](2_05_embryo_benchmark_inference.md)
