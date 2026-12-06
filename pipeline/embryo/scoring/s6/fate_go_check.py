"""Gene Ontology test of the signed IG of the fate attribution, per branch (step 4 of methods/2_16_fate_attribution.md). CPU only.

For each branch: signed IG per panel gene, mean of the seeds 42, 1 and 2 (genes_s<seed>.csv of fate_ig.py).
Terms: GO_Biological_Process_2023 (Enrichr library, human symbols), restricted to the terms that match the keyword pattern PAT
below and that contain at least 5 panel genes. Test: two-sided Mann-Whitney U test of the signed IG of the genes of the term
against all other panel genes. FDR: Benjamini-Hochberg within each branch over the tested terms.

This table is a selection-free companion of fate_literature_check.csv. It is not an input of Figure S6.

Inputs  (S6 = eval_paths.SCORES/s6)
  S6/fate/<branch>/genes_s{42,1,2}.csv                            (step 1 of methods/2_16_fate_attribution.md)
  $DEVO_PAPER_DATA/genesets/GO_Biological_Process_2023.gmt        Enrichr library file (or the path in GO_GMT)
Output
  S6/tables/fate_go_signed_ig_check.csv   one row per (branch, term): n genes, mean percentile of signed IG, P, FDR, top genes
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

S6 = P.SCORES / 's6'
R = os.environ.get('S6_FATE_DIR', str(S6 / 'fate'))
OUT = os.environ.get('S6_TABLE_DIR', str(S6 / 'tables'))
GMT = os.environ.get('GO_GMT', str(P.DATA / 'genesets' / 'GO_Biological_Process_2023.gmt'))
BRANCHES = ['ps7.25', 'cle8.0', 'nc8.55', 'splM8.0']; SEEDS = ['42', '1', '2']; MIN_GENES = 5
PAT = re.compile(r'neural plate|neuroectoderm|neural tube|mesoderm|gastrulation|epithelial to mesenchymal|canonical Wnt|'
                 r'BMP signaling|neural crest|glial|Schwann|osteoblast|ossification|heart field|'
                 r'cardiac muscle cell differentiation|heart tube|somit|spinal cord', re.I)

lib = {l.split('\t')[0]: [x for x in l.rstrip('\n').split('\t')[2:] if x] for l in open(GMT)}
rows = []
for t in BRANCHES:
    D = sum(pd.read_csv(f'{R}/{t}/genes_s{s}.csv').set_index('gene')[['IG_signed']] for s in SEEDS) / len(SEEDS)
    pc = D.IG_signed.rank(pct=True)
    for term, g in lib.items():
        if not PAT.search(term): continue
        s = [x for x in g if x in D.index]
        if len(s) < MIN_GENES: continue
        rows.append(dict(branch=t, term=term, n=len(s), mean_pct=pc.loc[s].mean(),
                         P=mannwhitneyu(D.IG_signed.loc[s], D.IG_signed.drop(s), alternative='two-sided').pvalue,
                         top=','.join(D.loc[s].IG_signed.abs().sort_values(ascending=False).index[:6])))
G = pd.DataFrame(rows)
G['FDR_within_branch'] = G.groupby('branch').P.transform(lambda p: multipletests(p, method='fdr_bh')[1])
G = G.sort_values(['branch', 'P'])
os.makedirs(OUT, exist_ok=True)
G.to_csv(f'{OUT}/fate_go_signed_ig_check.csv', index=False)
print(G.groupby('branch').size().to_string())
for t, g in G.groupby('branch', sort=False): print(t, g.head(3)[['term', 'n', 'P', 'FDR_within_branch']].to_string(index=False))
