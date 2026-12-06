"""Zebrafish gene -> column of the 1,925-gene panel (human symbols). Module of step 1 of methods/4b_01_zebrafish_atlas_and_designs.md (imported by build_zscape.py).

Recipe (the one used for the zebrafish embryo data of the pretraining set):
  ENSDARG -> zebrafish symbol (table obtained from mygene) -> human symbol (HOM_AllOrganism.rpt, case-insensitive, shared
  DB Class Key, restricted to zebrafish_genes.csv, dict LAST-WINS) -> duplicate human columns MERGED BY MEAN of raw counts ->
  subset to the panel (filtered_genes.npy, 1,925 genes) -> normalize_total(1e4) over the 1,925 -> log1p.
build_map() returns, for a list of ENSDARG ids (+ fallback symbols), the panel column index (or -1).

Inputs:  $DEVO_PAPER_WORK/embryo/datasets/{zebrafish_genes.csv, HOM_AllOrganism.rpt, filtered_genes.npy} (data folder of the embryo part),
         pipeline/zebrafish/configs/ensembl_to_symbol_zebrafish.json
Outputs: none (functions only)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import json, numpy as np, pandas as pd
DS = ZC.DEVO_DS

def zf_to_human_dict():
    zg = pd.read_csv(f'{DS}/zebrafish_genes.csv', index_col=0, header=None).index.astype(str).tolist()
    data = pd.read_csv(f'{DS}/HOM_AllOrganism.rpt', sep='\t', header=0, low_memory=False)
    data['Symbol_upper'] = data['Symbol'].str.upper()
    species_map = {g.upper(): g for g in zg}
    out = {}
    for key, group in data.groupby('DB Class Key'):          # same iteration order as preprocess_utils
        h = group[group['Common Organism Name'] == 'human']
        s = group[group['Common Organism Name'].str.contains('zebrafish', case=False)]
        if h.empty or s.empty:
            continue
        hs = h['Symbol'].values[0]
        for su in s['Symbol_upper']:
            if su in species_map:
                out[species_map[su]] = hs                   # last-wins, as set_index().to_dict()
    return out

def build_map(ensembl_ids, fallback_symbols=None):
    filt = [str(g) for g in np.load(f'{DS}/filtered_genes.npy', allow_pickle=True)]
    fidx = {g: i for i, g in enumerate(filt)}
    e2s = json.load(open(f'{ZC.CONFIGS}/ensembl_to_symbol_zebrafish.json'))
    z2h = zf_to_human_dict()
    cols, src = [], []
    for k, e in enumerate(ensembl_ids):
        s = e2s.get(e); how = 'mygene'
        if s is None and fallback_symbols is not None:
            s = fallback_symbols[k]; how = 'fallback'
        h = z2h.get(s) if s is not None else None
        cols.append(fidx.get(h, -1) if h is not None else -1); src.append(how)
    return np.array(cols), filt, np.array(src)

def to_1925(R_csr, cols):
    """raw counts (cells x genes, csr) -> 1925 lognorm, duplicates MERGED BY MEAN."""
    import scipy.sparse as sp
    ok = cols >= 0
    cnt = np.bincount(cols[ok], minlength=1925).astype(np.float64)
    w = 1.0 / cnt[cols[ok]]
    M = sp.csr_matrix((w, (np.where(ok)[0], cols[ok])), shape=(len(cols), 1925))
    S = (R_csr @ M).tocsr().astype(np.float32)
    tot = np.asarray(S.sum(1)).ravel(); tot[tot == 0] = 1
    S = sp.diags((1e4 / tot).astype(np.float32)) @ S
    S.data = np.log1p(S.data)
    return S.tocsr()
