#!/usr/bin/env python
"""Gene identifier maps for the raw-count zarr (step 4 of methods/2_03_embryo_conditions_and_training_data.md).

Outputs, all under $DEVO_PAPER_WORK/embryo/gene_maps/:
  ensembl_to_symbol_zebrafish.json   Ensembl -> zebrafish gene symbol (mygene)
  mouse_to_human.json                mouse symbol -> human symbol (HOM_AllOrganism.rpt, shared "DB Class Key")
  zebrafish_to_human.json            zebrafish symbol -> human symbol (HOM_AllOrganism.rpt)
  mouse_ensembl_to_filt1925.json     mouse Ensembl identifier -> column of the 1,925-gene panel
  zebrafish_ensembl_to_filt1925.json zebrafish Ensembl identifier -> column of the 1,925-gene panel

Input   $DEVO_PAPER_WORK/embryo/datasets/HOM_AllOrganism.rpt, filtered_genes.npy,
        zebrafish_data/seurat_object_hpf10.h5ad and mouse_data/seurat_object_E10.5.h5ad (gene identifiers only)
        pipeline/embryo/configs/ensembl_to_symbol_mouse.json   (mouse Ensembl -> symbol; stored in the repository, no script here writes it)
Needs   network access for the mygene query (zebrafish symbols).
"""
import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK

import numpy as np
import pandas as pd
import scanpy as sc

DS = str(WORK / "embryo" / "datasets")
OUT_DIR = str(WORK / "embryo" / "gene_maps")
os.makedirs(OUT_DIR, exist_ok=True)
CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
HOM_PATH = f"{DS}/HOM_AllOrganism.rpt"
ZF_REF = f"{DS}/zebrafish_data/seurat_object_hpf10.h5ad"
MOUSE_REF = f"{DS}/mouse_data/seurat_object_E10.5.h5ad"
FILTERED_GENES = f"{DS}/filtered_genes.npy"

print("Loading HOM_AllOrganism.rpt...", flush=True)
hom = pd.read_csv(HOM_PATH, sep="\t", low_memory=False)
print(f"  HOM rows: {len(hom)}, organisms: {hom['Common Organism Name'].unique().tolist()}", flush=True)

mouse_rows = hom[hom["Common Organism Name"] == "mouse, laboratory"]
human_rows = hom[hom["Common Organism Name"] == "human"]
zf_rows    = hom[hom["Common Organism Name"] == "zebrafish"]
print(f"  mouse rows: {len(mouse_rows)}, human rows: {len(human_rows)}, zebrafish rows: {len(zf_rows)}", flush=True)

# Build species_symbol -> human_symbol via shared "DB Class Key"
hum_by_key = {row["DB Class Key"]: row["Symbol"] for _, row in human_rows.iterrows()}

def build_to_human(rows):
    out = {}
    for _, row in rows.iterrows():
        h = hum_by_key.get(row["DB Class Key"])
        if h:
            out[row["Symbol"]] = h
    return out

mouse_to_human = build_to_human(mouse_rows)
zf_to_human    = build_to_human(zf_rows)
print(f"  mouse -> human entries: {len(mouse_to_human)}", flush=True)
print(f"  zebrafish -> human entries: {len(zf_to_human)}", flush=True)

with open(os.path.join(OUT_DIR, "mouse_to_human.json"), "w") as f:
    json.dump(mouse_to_human, f)
with open(os.path.join(OUT_DIR, "zebrafish_to_human.json"), "w") as f:
    json.dump(zf_to_human, f)
print("HOM mappings written.", flush=True)

# Zebrafish ENSEMBL -> symbol via mygene (batched)
print("\nLoading zebrafish reference h5ad var_names...", flush=True)
zf_adata = sc.read_h5ad(ZF_REF, backed="r")
zf_ensembl = list(zf_adata.var_names)
print(f"  zebrafish ENSEMBL ids: {len(zf_ensembl)}", flush=True)

print("Querying mygene for zebrafish symbols (batched)...", flush=True)
import mygene
mg = mygene.MyGeneInfo()
t0 = time.time()
results = mg.getgenes(zf_ensembl, fields="symbol", species="zebrafish")
print(f"  mygene done in {time.time()-t0:.1f}s, got {len(results)} responses", flush=True)

ens_to_sym_zf = {}
n_hit = 0
for r in results:
    ens = r.get("query")
    sym = r.get("symbol")
    if ens and sym:
        ens_to_sym_zf[ens] = sym
        n_hit += 1
print(f"  matched {n_hit}/{len(zf_ensembl)} ({100*n_hit/len(zf_ensembl):.1f}%)", flush=True)

with open(os.path.join(OUT_DIR, "ensembl_to_symbol_zebrafish.json"), "w") as f:
    json.dump(ens_to_sym_zf, f)
print("Zebrafish ENSEMBL->symbol cached.", flush=True)

# Now build per-species ENSEMBL -> filtered_genes column index
print("\nBuilding per-species ENSEMBL -> 1925-gene index mapping...", flush=True)
filtered_genes = list(np.load(FILTERED_GENES, allow_pickle=True))
filt_to_idx = {g: i for i, g in enumerate(filtered_genes)}

# Mouse: load mouse ref and ENSEMBL->symbol cached
with open(os.path.join(CONFIGS, "ensembl_to_symbol_mouse.json")) as f:
    ens_to_sym_mouse = json.load(f)

mouse_adata = sc.read_h5ad(MOUSE_REF, backed="r")
mouse_ensembl = list(mouse_adata.var_names)
# Chain: ENSMUSG -> mouse_sym -> human_sym -> filt index
def chain_idx(ensembl_ids, ens_to_sym, sym_to_human, filt_to_idx):
    src_col_to_filt_idx = {}
    for i, eid in enumerate(ensembl_ids):
        sym = ens_to_sym.get(eid)
        if sym is None:
            continue
        hsym = sym_to_human.get(sym)
        if hsym is None:
            continue
        fidx = filt_to_idx.get(hsym)
        if fidx is None:
            continue
        src_col_to_filt_idx[i] = fidx
    return src_col_to_filt_idx

mouse_map = chain_idx(mouse_ensembl, ens_to_sym_mouse, mouse_to_human, filt_to_idx)
zf_map    = chain_idx(zf_ensembl,    ens_to_sym_zf,    zf_to_human,    filt_to_idx)
print(f"  mouse: {len(mouse_map)} columns map to {len(set(mouse_map.values()))} unique filt indices (of 1925)", flush=True)
print(f"  zebrafish: {len(zf_map)} columns map to {len(set(zf_map.values()))} unique filt indices (of 1925)", flush=True)

# Save as {ensembl_id: filt_idx} json
mouse_ensembl_to_filt = {mouse_ensembl[i]: idx for i, idx in mouse_map.items()}
zf_ensembl_to_filt    = {zf_ensembl[i]: idx for i, idx in zf_map.items()}
with open(os.path.join(OUT_DIR, "mouse_ensembl_to_filt1925.json"), "w") as f:
    json.dump(mouse_ensembl_to_filt, f)
with open(os.path.join(OUT_DIR, "zebrafish_ensembl_to_filt1925.json"), "w") as f:
    json.dump(zf_ensembl_to_filt, f)
print("Per-species ENSEMBL->1925 maps written.", flush=True)
print("\nDone.", flush=True)
