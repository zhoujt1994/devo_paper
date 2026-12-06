"""Locations of the mouse cortex (Schwarz 2026, GEO GSE328363) chain (module; steps of Figure 3E to 3I and S9D:
methods/3_06_asd_mouse_cortex_data.md, 3_07_asd_developmental_delay.md and 3_08_asd_token_effect.md).

RAW      downloaded files GSE328363_<tag>_diet_seurat_RNA_assay.rds
H        intermediates of this chain, with the sub-folder names of the working tree (panel/, pseudobulk/, build/,
         deseq_results/, deseq_time/, preds_cp/, preds2/, preds2x/)
TAB      conditioning tables with the rows that this chain adds (stage, disease, drug, stage position u)
ZARR     training zarrs of this chain (schwarz_time.zarr, schwarz2_human<TAG>.zarr)
DIS      intermediates of the human disease atlas (pseudobulk, DESeq2 tables, healthy-to-disease training pairs)
BASE     folder of the conditioning tables of the Devo package (GPT_embeddings_{disease,drug,growth_factor}.tsv) and of
         the embryo stage tables (GPT_embeddings_stage_alltime.tsv, stage_U_label_v2_alltime.tsv); set DEVO_DATASETS_DIR
PANEL_MAP  configs/panel_human_mouse.tsv: the 1,925 panel genes (human symbol, mouse ortholog), in the gene order of the model
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA, WORK

RAW = DATA / "organoid_disease" / "schwarz2026"
H = WORK / "organoid_disease" / "schwarz2026"
TAB = H / "tables"
ZARR = H / "zarr"
DIS = WORK / "organoid_disease" / "disease"
BASE = Path(os.environ.get("DEVO_DATASETS_DIR", str(WORK / "embryo" / "datasets")))
CFG = Path(__file__).resolve().parents[1] / "configs"
PANEL_MAP = CFG / "panel_human_mouse.tsv"
CKPT = WORK / "organoid_disease" / "checkpoints"

STAGE_EMBED = TAB / "GPT_embeddings_stage_alltime_schwarz.tsv"
STAGE_U = TAB / "stage_U_label_v2_alltime_schwarz.tsv"
DISEASE_EMBED = TAB / "GPT_embeddings_disease_schwarz2.tsv"
DRUG_EMBED = TAB / "GPT_embeddings_drug_schwarz2.tsv"
