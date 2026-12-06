#!/usr/bin/env python
"""Condition tokens of the mouse models (step 5 of methods/3_06_asd_mouse_cortex_data.md).

  disease   row `mouse_disease_Autism spectrum disorder` = a copy of the existing HUMAN text embedding of the same label
  drug      row `mouse_drug_<Gene> knockout` = ESM-2 (facebook/esm2_t33_650M_UR50D, 1,280-d, mean over all residues with
            1,022-residue windows) of the reviewed MOUSE protein, centred on the mean of the 11 genes, unit norm, then
            ZERO-PADDED to the 3,072 columns of the existing drug table. `mouse_drug_none` is left as it is.
  stage / u unchanged from make_tokens.py.
The protein sequences are read from configs/esm_mouse.json (UniProt accessions, lengths and sequences that were used); when
that file is absent they are fetched from UniProt.

Inputs   SP.BASE/GPT_embeddings_drug.tsv; SP.TAB/GPT_embeddings_disease_schwarz.tsv (make_tokens.py); configs/esm_mouse.json
Outputs  SP.TAB/GPT_embeddings_disease_schwarz2.tsv, SP.TAB/GPT_embeddings_drug_schwarz2.tsv, SP.H/gene_ko_labels.csv
Resources used: 1 GPU, 24 GB requested (0.6 GB used), 12 s (launcher run_tokens_v2.sh).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import json, os, time, urllib.parse, urllib.request
import numpy as np, pandas as pd
from esm_embed import embed_sequences
DS = str(SP.BASE); H = str(SP.H); TAB = str(SP.TAB)
GENO = {"Ash1l+/-": "Ash1l", "Bckdk-/-": "Bckdk", "Cul3+/-": "Cul3", "Hnrnpu+/-": "Hnrnpu", "Kdm6b+/-": "Kdm6b", "Kmt5b+/-": "Kmt5b",
        "Ptchd1-/y": "Ptchd1", "Setd5+/-": "Setd5", "Trip12+/-": "Trip12", "Usp7+/-": "Usp7", "Wac+/-": "Wac"}


def fetch(gene):
    q = f"gene_exact:{gene} AND organism_id:10090 AND reviewed:true"
    url = "https://rest.uniprot.org/uniprotkb/search?query=" + urllib.parse.quote(q) + "&format=json&fields=accession,gene_names,sequence,length&size=10"
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                res = json.loads(r.read().decode()).get("results", []); break
        except Exception as e:                                       # noqa: BLE001
            err = e; time.sleep(3 * (k + 1))
    else:
        raise RuntimeError(f"UniProt failed for {gene}: {err}")
    assert res, f"no reviewed mouse entry for {gene}"
    b = max(res, key=lambda r: r["sequence"]["length"]); name = b.get("genes", [{}])[0].get("geneName", {}).get("value")
    assert name and name.lower() == gene.lower(), (gene, name)
    return dict(gene=gene, accession=b["primaryAccession"], length=b["sequence"]["length"], seq=b["sequence"]["value"])


cache = str(SP.CFG / "esm_mouse.json")
recs = json.load(open(cache)) if os.path.exists(cache) else {g: fetch(g) for g in GENO.values()}
json.dump(recs, open(cache, "w"))
for g, r in recs.items():
    print(f"  {g:<7} {r['accession']:<8} len={r['length']}")
emb, dim = embed_sequences({g: recs[g]["seq"] for g in GENO.values()}, "facebook/esm2_t33_650M_UR50D")
raw = np.vstack([emb[g] for g in GENO.values()]); raw /= np.linalg.norm(raw, axis=1, keepdims=True)
c = raw - raw.mean(0); c /= np.linalg.norm(c, axis=1, keepdims=True)
drug = pd.read_csv(f"{DS}/GPT_embeddings_drug.tsv", sep="\t", index_col=0); W = drug.shape[1]; assert dim < W
pad = np.zeros((len(c), W)); pad[:, :dim] = c
nd = pd.DataFrame(pad, index=[f"mouse_drug_{g} knockout" for g in GENO.values()], columns=drug.columns)
o = pd.concat([drug, nd]); o.index.name = drug.index.name; assert not o.index.duplicated().any(); o.to_csv(f"{TAB}/GPT_embeddings_drug_schwarz2.tsv", sep="\t")
dis = pd.read_csv(f"{TAB}/GPT_embeddings_disease_schwarz.tsv", sep="\t", index_col=0)
row = dis.loc[["human_disease_Autism spectrum disorder"]].copy(); row.index = ["mouse_disease_Autism spectrum disorder"]
o2 = pd.concat([dis, row]); o2.index.name = dis.index.name; assert not o2.index.duplicated().any(); o2.to_csv(f"{TAB}/GPT_embeddings_disease_schwarz2.tsv", sep="\t")
pd.Series({k: f"{v} knockout" for k, v in GENO.items()}).to_csv(f"{H}/gene_ko_labels.csv", header=["label"])
cc = c @ c.T; rc = raw @ raw.T; iu = np.triu_indices(len(c), 1); names = list(GENO.values())
print(f"raw cosine between genes: median {np.median(rc[iu]):.3f}; after centring: median {np.median(cc[iu]):.3f}, range {cc[iu].min():.2f} to {cc[iu].max():.2f}")
top = sorted(((cc[i, j], names[i], names[j]) for i, j in zip(*iu)), reverse=True)[:4]
print("nearest pairs after centring:", "; ".join(f"{a}-{b} {v:.2f}" for v, a, b in top))
print(f"drug table {o.shape}, norm of new rows {np.linalg.norm(pad, axis=1).round(3).tolist()[:3]}; 'none' row norm {np.linalg.norm(drug.loc['mouse_drug_none'].values):.3f}")
print("TOKENS_V2_DONE")
