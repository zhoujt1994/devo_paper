#!/usr/bin/env python
"""Inference with the ASD token model on mouse cortical cells (step 4 of methods/3_08_asd_token_effect.md).

Three kinds of generation, all with growth_factor `unknown`, 100 flow-matching steps and one sampler seed for every call:
  A  disease jump   source = the withheld wild-type animal at stage t (at most 2,000 nuclei, seeded draw), t -> t.
                    target tokens: healthy + none | Autism + none | Autism + each gene.   (source tokens healthy + none)
  B  mutant in time source = real cells of genotype g at stage s, s -> t for every t != s, Autism + gene on both frames.
  C  wild type time source = the withheld wild-type animal at stage s, s -> t, healthy + none.
Saved per call: population mean of the generated cells (and of the source cells). The figures use the rows of kind A with
the tokens `healthy` and `autism_only`.

Inputs   --ckpt; SP.H/build/cells.npz, wt_heldout_mask.npy; SP.H/gene_ko_labels.csv; the tables SP.STAGE_EMBED,
         SP.DISEASE_EMBED, SP.DRUG_EMBED, SP.STAGE_U
Output   SP.H/preds2/<tag>.npz
Resources used: 1 GPU, 2 GB (32 GB requested), about 8 minutes per checkpoint. Launcher run_schwarz2_gen.sh.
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
STAGES = {"cx_e14": "embryonic day 14.5", "cx_p4": "postnatal day 4", "cx_p14": "postnatal day 14"}
AUT = "Autism spectrum disorder"; N_SRC = 2000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    C.setup_env({"DEVO_STAGE_EMBED_PATH": str(SP.STAGE_EMBED), "DEVO_DISEASE_EMBED_PATH": str(SP.DISEASE_EMBED)},
                stage_u_path=str(SP.STAGE_U))
    os.environ["DEVO_FM_STEPS"] = "100"
    import torch
    assert torch.cuda.is_available()
    z = np.load(f"{H}/build/cells.npz", allow_pickle=False); wt_held = np.load(f"{H}/build/wt_heldout_mask.npy")
    ko = pd.read_csv(f"{H}/gene_ko_labels.csv", index_col=0)["label"].to_dict()
    cond = C.Cond(species="mouse"); model, diffusion = C.build_model(a.ckpt)
    drug = pd.read_csv(SP.DRUG_EMBED, sep="\t", index_col=0)
    dvec = lambda d: drug.loc[f"mouse_drug_{d}"].values.astype(np.float32)
    rng = np.random.default_rng(0); rows, vecs = [], []

    def gen(X, s0, s1, dis0, dis1, dr0, dr1):
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        cd = cond.pair(n=len(X), src_stage=STAGES[s0], tgt_stage=STAGES[s1], src_disease=dis0, tgt_disease=dis1, src_gf="unknown", tgt_gf="unknown", device="cuda")
        d = np.concatenate([np.tile(dvec(dr0), (len(X), 1)), np.tile(dvec(dr1), (len(X), 1))], axis=1)
        assert tuple(cd["drug"].shape) == d.shape, (cd["drug"].shape, d.shape)
        cd["drug"] = torch.from_numpy(d).to("cuda")
        return C.one_step(model, diffusion, torch.from_numpy(X).to("cuda"), cd).astype(np.float64).mean(0)

    def keep(kind, s0, s1, tok, v, n):
        rows.append((kind, s0, s1, tok, n)); vecs.append(v)

    def src(mask):
        pool = np.where(mask)[0]; idx = np.sort(rng.choice(pool, min(N_SRC, len(pool)), replace=False))
        X = z["X"][idx].astype(np.float32); rs = np.expm1(X[:100].astype(np.float64)).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3)
        return X

    for s in STAGES:
        X = src((z["tag"] == s) & wt_held); n = len(X)
        keep("source_wt", s, s, "WT", X.astype(np.float64).mean(0), n)
        keep("A", s, s, "healthy", gen(X, s, s, "healthy", "healthy", "none", "none"), n)
        keep("A", s, s, "autism_only", gen(X, s, s, "healthy", AUT, "none", "none"), n)
        for g, lab in ko.items():
            keep("A", s, s, g, gen(X, s, s, "healthy", AUT, "none", lab), n)
        for t in STAGES:
            if t != s:
                keep("C", s, t, "WT", gen(X, s, t, "healthy", "healthy", "none", "none"), n)
        for g, lab in ko.items():
            Xm = src((z["tag"] == s) & (z["genotype"] == g)); keep("source_mut", s, s, g, Xm.astype(np.float64).mean(0), len(Xm))
            for t in STAGES:
                if t != s:
                    keep("B", s, t, g, gen(Xm, s, t, AUT, AUT, lab, lab), len(Xm))
        print(f"  [{s}] done", flush=True)
    os.makedirs(f"{H}/preds2", exist_ok=True); r = np.array(rows, dtype=object)
    assert np.isfinite(np.array(vecs)).all()
    np.savez_compressed(f"{H}/preds2/{a.tag}.npz", vec=np.array(vecs), kind=r[:, 0].astype(str), s0=r[:, 1].astype(str), s1=r[:, 2].astype(str),
                        token=r[:, 3].astype(str), n=r[:, 4].astype(int))
    print(f"SCHW2_GEN_DONE {a.tag} rows={len(vecs)}", flush=True)


if __name__ == "__main__":
    main()
