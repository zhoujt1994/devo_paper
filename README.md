# devo_paper: code of the analyses and figures of the Devo manuscript

This repository holds the code that leads from the downloaded data to every main and supplementary figure of the paper:
data preparation, training, inference, scoring and plotting. The Devo model is a separate package and is not copied here;
it is the repository [siyuh/Devo](https://github.com/siyuh/Devo), and one commit of it (`73c5521`) serves every section. The first page of each section names
that commit and the earlier state of the code that trained the models of the section.

## Where to start

Start at [`methods/README.md`](methods/README.md). The pages in `methods/` follow the Results section of the paper,
paragraph by paragraph. Each page is a list of numbered steps with a description, the command, the inputs, the outputs and
links to the scripts. A figure panel is drawn by a step of its own, and its image is shown there.

| Results section | first page |
|---|---|
| Devo iterates and steers cell-state transitions across embryogenesis (Figure 2, S1 to S8) | [`methods/2_00_data_and_software.md`](methods/2_00_data_and_software.md) |
| Development and its diversion by disease in human organoids (Figure 3, S9) | [`methods/3_00_data_and_software.md`](methods/3_00_data_and_software.md) |
| Devo predicts the response to untested morphogen combinations (Figure 4A to 4C, S10) | [`methods/4a_00_data_and_software.md`](methods/4a_00_data_and_software.md) |
| Devo predicts how genetic knockouts alter zebrafish development (Figure 4D to 4I, S11, S12) | [`methods/4b_00_data_and_software.md`](methods/4b_00_data_and_software.md) |
| Devo predicts region-dependent aging of the mouse brain (Figure 5, S13 to S15) | [`methods/5_00_data_and_software.md`](methods/5_00_data_and_software.md) |
| Devo predicts the progression of lung precursor lesions (Figure 6, S16, S17) | [`methods/6_00_data_and_software.md`](methods/6_00_data_and_software.md) |

## Layout

| folder | content |
|---|---|
| `methods/` | the walk-through pages and the images of the panels (`methods/img/`) |
| `pipeline/<group>/` | data preparation, training, inference and scoring scripts; groups: `embryo`, `baselines` (comparison methods of the embryo benchmark), `organoid_disease`, `morphogen`, `zebrafish`, `aging`, `lung` |
| `pipeline/env.sh` | sets `DEVO_PAPER_DATA` (downloaded data, default `data/`) and `DEVO_PAPER_WORK` (everything that the steps write, default `work/`) |
| `code/<group>/` | the plotting scripts, one per panel or group of panels |
| `code/common/` | `paths.py` (all locations of the plotting scripts) and `style.py` (matplotlib settings) |
| `source_data/<group>/` | the tables that the plotting scripts read. They are not in the GitHub repository; they are provided with the source data of the paper |
| `panels/` | output of the plotting scripts (not tracked) |
| `tools/` | `build_book_nav.py` (navigation and contents of `methods/`) and `check_book.py` (links, images and step numbers of the pages) |

Commands are written for the root of the repository, after `source pipeline/env.sh`. A plotting script reads from
`source_data/` and writes to `panels/`:

```bash
python code/embryo/plot_fig2h_steer.py        # writes panels/Figure2/fig2h_steer.pdf
```

## Environment

Python 3.12 with numpy 2.2, pandas 2.3, scipy 1.16, matplotlib 3.10, seaborn 0.13, scikit-learn 1.7, statsmodels 0.14, anndata 0.12,
scanpy 1.11, Pillow 11.3. Figure 3H also needs gseapy 1.3.1 and one gene set file that is downloaded separately (the step that draws Figure 3H gives the command). The t-SNE embeddings were computed with ALLCools 1.0.23 (openTSNE 1.0.2).
The panels use the Helvetica font; the scripts of Figures 5, 6 and S13 to S17 use Arial.

## Names used in the tables

| name in tables and scripts | meaning in the paper |
|---|---|
| `hoct_symdrop_latae200r5` (`v2u_` prefix in run names) | Devo, latent model of the embryo; seeds 42, 1, 2 |
| `hoct_symdrop` | Devo in gene space (ablation arm) |
| `state_expr_nc_tgt_bal` | STATE, expression output, species-balanced training |
| `cf_gene_alnu_s*_it180000` | CellFlow, gene space, checkpoint at 180,000 iterations |
| `gensrc` in a column name | rollout: the model's own output is the source of the next step |
| `per-CT`, `pop` | scored within cell types, scored over the whole population |
| `lat_sc` | Devo trained on the zebrafish knockout atlas from random initialization |
