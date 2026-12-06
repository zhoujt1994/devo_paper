#!/usr/bin/env python
"""Effect of ONE named disease token on mouse wild-type cells of the withheld animal, at each stage (step 5 of methods/3_08_asd_token_effect.md).

At each stage, at most 2,000 nuclei of the withheld wild-type animal (seeded draw) are generated t -> t twice, with the
target token `healthy` and with the named token, with the same sampler seed and 100 flow-matching steps.
Inputs   --ckpt; --disease (label of the token); SP.H/build/cells.npz, wt_heldout_mask.npy; the tables SP.STAGE_EMBED,
         SP.DISEASE_EMBED, SP.STAGE_U
Output   SP.H/preds2x/<tag>.npz with the population mean under `healthy` and under the token
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import argparse, os
import numpy as np
import disease_common as C
H = str(SP.H)
STAGES = {"cx_e14": "embryonic day 14.5", "cx_p4": "postnatal day 4", "cx_p14": "postnatal day 14"}
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--disease", required=True); a = ap.parse_args()
C.setup_env({"DEVO_STAGE_EMBED_PATH": str(SP.STAGE_EMBED), "DEVO_DISEASE_EMBED_PATH": str(SP.DISEASE_EMBED)},
            stage_u_path=str(SP.STAGE_U))
os.environ["DEVO_FM_STEPS"] = "100"
import torch
z = np.load(f"{H}/build/cells.npz", allow_pickle=False); held = np.load(f"{H}/build/wt_heldout_mask.npy")
cond = C.Cond(species="mouse"); model, diffusion = C.build_model(a.ckpt); rng = np.random.default_rng(0); rows, vecs = [], []
for s in STAGES:
    pool = np.where((z["tag"] == s) & held)[0]; X = z["X"][np.sort(rng.choice(pool, min(2000, len(pool)), replace=False))].astype(np.float32)
    for tok in ("healthy", a.disease):
        torch.manual_seed(0); np.random.seed(0)
        cd = cond.pair(n=len(X), src_stage=STAGES[s], tgt_stage=STAGES[s], src_disease="healthy", tgt_disease=tok, src_gf="unknown", tgt_gf="unknown", device="cuda")
        rows.append((s, tok)); vecs.append(C.one_step(model, diffusion, torch.from_numpy(X).to("cuda"), cd).astype(np.float64).mean(0))
os.makedirs(f"{H}/preds2x", exist_ok=True)
np.savez_compressed(f"{H}/preds2x/{a.tag}.npz", vec=np.array(vecs), s0=np.array([r[0] for r in rows]), token=np.array(["healthy" if r[1] == "healthy" else "token" for r in rows]))
print("XDIS_GEN_DONE", a.tag)
