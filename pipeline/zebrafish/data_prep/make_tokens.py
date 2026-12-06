"""Step 5 of methods/4b_01_zebrafish_atlas_and_designs.md. Knockout tokens: the ESM-2 vectors that zesta.h5ad carries in uns['gene_embeddings'] (2,560-d per gene; the ESM-2
model is not recorded in the file). The same vectors are used for every model.
  per gene: centred on the mean of the 23 target genes, unit norm
  knockout: single -> its gene vector; double -> mean of the two gene vectors, renormalised to unit norm

Inputs:  $DEVO_PAPER_DATA/zscape/zesta.h5ad, $DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_drug.tsv (data folder of the embryo part)
Outputs ($DEVO_PAPER_WORK/zebrafish/data/tables/):
  GPT_embeddings_drug_zscape.tsv   drug table of Devo = the rows of GPT_embeddings_drug.tsv unchanged + rows
                                   'zebrafish_drug_<ko>' = token zero-padded to the 3,072 columns of the table. Controls keep
                                   'zebrafish_drug_none'.
  ko_tokens_2560.npz               {ko: 2560-d token} for STATE (control = zeros, added by the STATE builder)
Usage: python pipeline/zebrafish/data_prep/make_tokens.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, numpy as np, pandas as pd, anndata as ad
os.makedirs(f'{B}/data/tables', exist_ok=True)
z = ad.read_h5ad(f'{ZC.DL}/zesta.h5ad', backed='r'); ge = {k: np.asarray(v, np.float64) for k, v in z.uns['gene_embeddings'].items()}
genes = sorted(k for k in ge if k != 'control'); E = np.stack([ge[g] for g in genes]); mu = E.mean(0)
unit = {g: (ge[g] - mu) / np.linalg.norm(ge[g] - mu) for g in genes}
kos = sorted(set(z.obs['gene1+gene2'].astype(str).str.replace('+negative', '', regex=False)) - {'control'})
tok = {}
for k in kos:
    v = np.mean([unit[g] for g in k.split('+')], 0); tok[k] = v / np.linalg.norm(v)
drug = pd.read_csv(f'{ZC.DEVO_DS}/GPT_embeddings_drug.tsv', sep='\t', index_col=0)
W = drug.shape[1]; pad = np.zeros((len(kos), W)); pad[:, :2560] = np.stack([tok[k] for k in kos])
new = pd.DataFrame(pad, index=[f'zebrafish_drug_{k}' for k in kos], columns=drug.columns); new.index.name = drug.index.name
out = pd.concat([drug, new]); assert not out.index.duplicated().any()
out.to_csv(f'{B}/data/tables/GPT_embeddings_drug_zscape.tsv', sep='\t')
np.savez(f'{B}/data/tables/ko_tokens_2560.npz', **tok)
S = np.stack([tok[k] for k in kos]); C = S @ S.T
print(len(genes), 'genes', len(kos), 'knockouts; width', W, '| none-row norm', round(float(np.linalg.norm(drug.loc['zebrafish_drug_none'])), 3))
print('cos(cdx4, cdx4+cdx1a)=%.3f cos(tbx16, tbx16+msgn1)=%.3f median off-diag cos=%.3f' % (C[kos.index('cdx4'), kos.index('cdx4+cdx1a')], C[kos.index('tbx16'), kos.index('tbx16+msgn1')], np.median(C[np.triu_indices(len(kos), 1)])))
