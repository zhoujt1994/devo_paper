#!/usr/bin/env python
"""Per-animal prediction of a later stage from the animal's own cells of an earlier stage (step 3 of methods/3_07_asd_developmental_delay.md).

For every animal (wild type and mutant) sampled at s, all of its cells are moved s -> t in one step (default moves
E14.5 -> P4 and P4 -> P14; --moves cx_e14:cx_p14 for E14.5 -> P14), 100 flow-matching steps, sampler seed 0 for every call:
  src   healthy token, no gene token: the genotype is only in the source cells (every animal, wild type included)
  tok   Autism + gene token on both frames (mutant animals; only with --tok 1, for a model that was trained with these
        tokens; the wild-type-only model of the paper is run with --tok 0)
Saved: mean of the generated cells per (animal, class of the SOURCE cell, classes with at least 30 cells) and per animal over
all cells ("ALL"), with counts.

Inputs   --ckpt (Devo checkpoint); SP.H/build/cells.npz; SP.H/gene_ko_labels.csv; the tables SP.STAGE_EMBED, SP.DISEASE_EMBED,
         SP.DRUG_EMBED, SP.STAGE_U
Output   SP.H/preds_cp/<tag>.npz
Resources used: 1 GPU, 2 GB (32 GB requested), 12 minutes (two moves) or 6 minutes (one move). Launcher run_clockpred.sh.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import argparse, os
import numpy as np, pandas as pd
import disease_common as C
H = str(SP.H)
STAGES = {"cx_e14": "embryonic day 14.5", "cx_p4": "postnatal day 4", "cx_p14": "postnatal day 14"}; AUT = "Autism spectrum disorder"
MOVES = [("cx_e14", "cx_p4"), ("cx_p4", "cx_p14")]; MINC = 30
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--tok", type=int, default=1)
ap.add_argument("--moves", default="", help="e.g. cx_e14:cx_p14 ; default = the two adjacent moves"); a = ap.parse_args()
if a.moves:
    MOVES = [tuple(m.split(":")) for m in a.moves.split(",")]
C.setup_env({"DEVO_STAGE_EMBED_PATH": str(SP.STAGE_EMBED), "DEVO_DISEASE_EMBED_PATH": str(SP.DISEASE_EMBED)},
            stage_u_path=str(SP.STAGE_U))
os.environ["DEVO_FM_STEPS"] = "100"
import torch
assert torch.cuda.is_available()
z = np.load(f"{H}/build/cells.npz", allow_pickle=False)
ko = pd.read_csv(f"{H}/gene_ko_labels.csv", index_col=0)["label"].to_dict()
cond = C.Cond(species="mouse"); model, diffusion = C.build_model(a.ckpt)
drug = pd.read_csv(SP.DRUG_EMBED, sep="\t", index_col=0); dvec = lambda d: drug.loc[f"mouse_drug_{d}"].values.astype(np.float32)
rows, vecs = [], []


def gen(X, s0, s1, dis, dr):
    torch.manual_seed(0); np.random.seed(0)
    cd = cond.pair(n=len(X), src_stage=STAGES[s0], tgt_stage=STAGES[s1], src_disease=dis, tgt_disease=dis, src_gf="unknown", tgt_gf="unknown", device="cuda")
    d = np.tile(np.concatenate([dvec(dr), dvec(dr)]), (len(X), 1)); assert tuple(cd["drug"].shape) == d.shape
    cd["drug"] = torch.from_numpy(d).to("cuda")
    return C.one_step(model, diffusion, torch.from_numpy(X).to("cuda"), cd).astype(np.float64)


for s, t in MOVES:
    at = z["tag"] == s
    for smp in sorted(set(z["sample"][at])):
        idx = np.where(at & (z["sample"] == smp))[0]; g = z["genotype"][idx[0]]; assert (z["genotype"][idx] == g).all()
        X = z["X"][idx].astype(np.float32); cls = z["cls"][idx]
        for kind in (["src", "tok"] if (a.tok and g != "WT") else ["src"]):
            Y = gen(X, s, t, *((AUT, ko[g]) if kind == "tok" else ("healthy", "none")))
            rows.append((kind, s, t, smp, g, "ALL", len(idx))); vecs.append(Y.mean(0))
            for c in np.unique(cls):
                if (cls == c).sum() >= MINC:
                    rows.append((kind, s, t, smp, g, c, int((cls == c).sum()))); vecs.append(Y[cls == c].mean(0))
    print(f"  [{s} -> {t}] {len(set(z['sample'][at]))} animals done", flush=True)
os.makedirs(f"{H}/preds_cp", exist_ok=True); r = np.array(rows, dtype=object); assert np.isfinite(np.array(vecs)).all()
np.savez_compressed(f"{H}/preds_cp/{a.tag}.npz", vec=np.array(vecs), kind=r[:, 0].astype(str), s0=r[:, 1].astype(str), s1=r[:, 2].astype(str), sample=r[:, 3].astype(str),
                    genotype=r[:, 4].astype(str), cls=r[:, 5].astype(str), n=r[:, 6].astype(int))
print(f"CP_GEN_DONE {a.tag} rows={len(vecs)}", flush=True)
