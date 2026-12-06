#!/usr/bin/env python
"""Conditioning rows for the mouse cortex stages (step 3 of methods/3_06_asd_mouse_cortex_data.md).

No text embedding is computed. The three new stages reuse the text row of "mouse_embryonic day 13.5" (the last trained mouse
stage) and differ by the position value u only: E14.5 0.76, P4 0.90, P14 1.00 (E13.5 is 0.70 and the trained mouse scale
advances 0.06 per day before birth; the two postnatal values are a monotone choice, not a measurement).
The script also appends one row per mouse genotype to the disease table: unit vectors built to look like the existing
disease tokens (with c = the median cosine between the existing human disease tokens and m = their unit mean direction,
token = sqrt(c) * m + sqrt(1 - c) * a unit random vector orthogonal to m, seeded by the label). These genotype rows are not
used by any model of the paper (the paper's models use the tokens of make_tokens_v2.py); they stay in the table because
make_tokens_v2.py starts from this table.

Inputs   SP.BASE/GPT_embeddings_disease.tsv, GPT_embeddings_growth_factor.tsv, GPT_embeddings_drug.tsv (Devo package tables)
         SP.BASE/GPT_embeddings_stage_alltime.tsv, stage_U_label_v2_alltime.tsv (stage tables of the embryo model)
Outputs  SP.TAB/GPT_embeddings_disease_schwarz.tsv, GPT_embeddings_stage_alltime_schwarz.tsv, stage_U_label_v2_alltime_schwarz.tsv
         SP.H/genotype_labels.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import zlib
import numpy as np, pandas as pd
EV = DS = str(SP.BASE); SP.TAB.mkdir(parents=True, exist_ok=True)
dis = pd.read_csv(f"{DS}/GPT_embeddings_disease.tsv", sep="\t", index_col=0); stg = pd.read_csv(f"{EV}/GPT_embeddings_stage_alltime.tsv", sep="\t", index_col=0)
u = pd.read_csv(f"{EV}/stage_U_label_v2_alltime.tsv", sep="\t", index_col=0)
hd = dis[dis.index.str.startswith("human_disease_") & ~dis.index.str.endswith("healthy")].values.astype(float)
hn = hd / np.linalg.norm(hd, axis=1, keepdims=True); cc = hn @ hn.T; c = float(np.median(cc[np.triu_indices(len(hn), 1)]))
m = hn.mean(0); m /= np.linalg.norm(m); norm = float(np.median(np.linalg.norm(hd, axis=1)))
GENO = {"Ash1l+/-": "Ash1l heterozygous knockout", "Bckdk-/-": "Bckdk homozygous knockout", "Cul3+/-": "Cul3 heterozygous knockout",
        "Hnrnpu+/-": "Hnrnpu heterozygous knockout", "Kdm6b+/-": "Kdm6b heterozygous knockout", "Kmt5b+/-": "Kmt5b heterozygous knockout",
        "Ptchd1-/y": "Ptchd1 hemizygous knockout", "Setd5+/-": "Setd5 heterozygous knockout", "Trip12+/-": "Trip12 heterozygous knockout",
        "Usp7+/-": "Usp7 heterozygous knockout", "Wac+/-": "Wac heterozygous knockout"}
rows = {}
for lab in GENO.values():
    r = np.random.default_rng(zlib.crc32(lab.encode())).standard_normal(len(m)); r -= (r @ m) * m; r /= np.linalg.norm(r)
    rows[f"mouse_disease_{lab}"] = norm * (np.sqrt(c) * m + np.sqrt(1 - c) * r)
nd = pd.DataFrame(rows).T; nd.columns = dis.columns
STG = {"mouse_embryonic day 14.5": 0.76, "mouse_postnatal day 4": 0.90, "mouse_postnatal day 14": 1.00}
ns = pd.DataFrame({k: stg.loc["mouse_embryonic day 13.5"].values for k in STG}).T; ns.columns = stg.columns
nu = pd.DataFrame({u.columns[0]: STG}); nu.index.name = u.index.name
for a, b, f in ((dis, nd, "GPT_embeddings_disease_schwarz.tsv"), (stg, ns, "GPT_embeddings_stage_alltime_schwarz.tsv"), (u, nu, "stage_U_label_v2_alltime_schwarz.tsv")):
    o = pd.concat([a, b]); o.index.name = a.index.name; assert not o.index.duplicated().any(); o.to_csv(SP.TAB / f, sep="\t")
pd.Series(GENO).to_csv(SP.H / "genotype_labels.csv", header=["label"])
g = nd.values / np.linalg.norm(nd.values, axis=1, keepdims=True); gc = g @ g.T
print(f"existing human disease tokens: n={len(hd)}, median pairwise cosine {c:.3f}, median norm {norm:.3f}")
print(f"new genotype tokens: pairwise cosine {gc[np.triu_indices(11, 1)].min():.3f} to {gc[np.triu_indices(11, 1)].max():.3f}; cosine to existing tokens median {np.median(g @ hn.T):.3f}")
gf = pd.read_csv(f"{DS}/GPT_embeddings_growth_factor.tsv", sep="\t", index_col=0, usecols=[0, 1])
print("mouse_growth_factor_unknown present:", "mouse_growth_factor_unknown" in gf.index, "| mouse_disease_healthy:", "mouse_disease_healthy" in dis.index,
      "| mouse_drug_none:", "mouse_drug_none" in pd.read_csv(f"{DS}/GPT_embeddings_drug.tsv", sep="\t", index_col=0, usecols=[0, 1]).index)
print("TOKENS_DONE")
