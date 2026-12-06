"""Shared definitions of the zebrafish knockout benchmark (ZSCAPE): locations, condition ids and loading of measured cells.

Module used by every pipeline step of the zebrafish pages (methods/4b_01 to 4b_05). It is also imported by the common scorer
(`analyze_comprehensive.py --species zscape`), which calls `load_condition`.

Condition id = "<ko>@<hpf>", for example "tbxta@24", "cdx4+cdx1a@24", "control@36".
  suffix "~P12+P13"  only the embryos on these hash plates (plate = third field of the embryo hash `Oligo`)
  suffix "#A" / "#B" one half of the embryos of the condition (seeded split); the ceiling uses half A as the prediction and
                     half B as the reference

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad (step 1 of methods/4b_01_zebrafish_atlas_and_designs.md, labels added by step 2 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/embedding/obs_cache_<size>_<mtime>.npz (cache of the condition id and embryo of every cell)
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from common.paths import DATA, WORK, SRC, REPO

B = str(WORK / 'zebrafish')                       # every intermediate file of this group
DL = str(DATA / 'zscape')                         # downloaded atlas: trapnell_s3/*.gz and zesta.h5ad
# Files that belong to the embryo part of the pipeline or to the Devo data folder. Override with the environment variables
# (the names do not start with DEVO_ because the launchers clear every DEVO_* model switch before a run).
DEVO_DS = os.environ.get('ZSCAPE_DEVO_DATASETS', str(WORK / 'embryo' / 'datasets'))    # filtered_genes.npy, HOM_AllOrganism.rpt,
                                                                          # zebrafish_genes.csv, GPT_embeddings_*.tsv
EMBRYO = os.environ.get('ZSCAPE_EMBRYO_WORK', str(WORK / 'embryo'))         # stage tables, latent basis, pretrained checkpoints
LATENT_BASIS = os.environ.get('ZSCAPE_LATENT_BASIS', f'{EMBRYO}/latent/basis_embryo_train.npz')
CONFIGS = str(Path(__file__).resolve().parent / 'configs')

H5 = f'{B}/data/zscape_1925_lognorm.h5ad'
CT_COL = os.environ.get('ZSCAPE_CT_COL', 'cell_type_broad')
HALF_SEED = 20261119
MIN_PLATE_CELLS = 300        # same threshold as the source selection of the split builders
FALLBACKS = {}
_A = {}


def adata():
    if 'a' not in _A:
        import anndata as ad
        a = ad.read_h5ad(H5, backed='r')
        _A['a'] = a
        # condition id and embryo of every cell, cached next to the embedding, keyed by size and mtime of the h5ad
        st = os.stat(H5); key = f'{st.st_size}_{int(st.st_mtime)}'
        cp = f'{B}/embedding/obs_cache_{key}.npz'
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True); _A['cid'], _A['emb'] = z['cid'], z['emb']
        else:
            o = a.obs
            ko = o['gene1+gene2'].astype(str).str.replace('+negative', '', regex=False)
            _A['cid'] = (ko + '@' + o['timepoint'].astype(float).astype(int).astype(str)).values.astype(str)
            _A['emb'] = o['embryo'].astype(str).values.astype(str)
            try:
                np.savez(cp, cid=_A['cid'], emb=_A['emb'])
            except OSError:
                pass
    return _A['a']


def rows_of(cond):
    """Row indices (sorted) of a condition id, honouring an optional #A/#B embryo-half suffix."""
    a = adata()
    base, _, half = cond.partition('#')
    base, _, plates = base.partition('~')          # 'control@18~P12+P13' = only embryos on those hash plates (from Oligo)
    ix = np.where(_A['cid'] == base)[0]
    if plates:
        if 'plate' not in _A:
            _A['plate'] = np.array([e.split('_')[2] if e.count('_') >= 2 else '' for e in a.obs['Oligo'].astype(str).values])
        sub = ix[np.isin(_A['plate'][ix], plates.split('+'))]
        # Plate-match fallback rule, one place for every model: a plate-filtered control id with < MIN_PLATE_CELLS cells falls
        # back to the pooled cells of the same condition (for example control@24~P16 -> control@24), the same rule and
        # threshold that the split builders use (make_splits_v3.ctrl_src). Every fallback is recorded in FALLBACKS and printed once.
        if len(sub) >= MIN_PLATE_CELLS:
            ix = sub
        elif base.split('@')[0] == 'control':
            if cond not in FALLBACKS:
                FALLBACKS[cond] = (len(sub), len(ix)); print(f'[zscape] plate-match fallback: {cond} has {len(sub)} cells -> pooled {base} ({len(ix)})', flush=True)
        else:
            raise KeyError(f'zscape: plate filter on a non-control condition left {len(sub)} cells: {cond!r}')
    if len(ix) == 0:
        raise KeyError(f'zscape: no cells for condition {cond!r}')
    if half:
        embs = np.unique(_A['emb'][ix])
        perm = np.random.default_rng(HALF_SEED).permutation(embs)
        hA = set(perm[:len(embs) // 2])
        inA = np.array([e in hA for e in _A['emb'][ix]])
        ix = ix[inA] if half == 'A' else ix[~inA]
    return ix


def load_condition(cond, genes_only=False):
    """(X dense float32 lognorm 1925, cell-type labels lower-case, var_names) for a condition id."""
    a = adata()
    ix = rows_of(cond)
    X = a.X[ix]
    X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
    ct = a.obs[CT_COL].astype(str).str.lower().values[ix]
    return np.asarray(X, np.float32), np.asarray(ct), np.asarray(a.var_names)
