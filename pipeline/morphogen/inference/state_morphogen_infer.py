"""Inference of STATE on a morphogen test zarr, row aligned with the Devo output (called by the STATE launchers,
step 5 of methods/4a_02_morphogen_heldout_combinations.md, step 4 of methods/4a_03_morphogen_background_transfer.md, step 4 of methods/4a_04_morphogen_cross_validation.md, step 5 of methods/4a_06_morphogen_heldout_dose.md).

Inputs:  STATE_TEST_Z (test zarr), STATE_OUT (folder of make_state_morphogen1980_v3.py), STATE_MD (run folder),
         STATE_CKPT (checkpoint), STATE_USE_LATENT=1.
Outputs: STATE_PRED_DIR/morphogen_test_{generated,true,ctrl}_adata.h5ad.
The text below is the description by the author of the script.

STATE inference for the MORPHOGEN v3 baseline, aligned and actually predicting.

Port of state_organoid_infer.py. All three of its warnings apply here unchanged, and each
one is a silent failure, so each one is checked rather than trusted:

  1. NEVER use `state tx infer`. Its input h5ads label every cell `to_<target>`, so the CLI
     finds no control cells, prints "no control cells available; leaving rows unchanged",
     and writes its INPUT back out. measured |pred - input| == 0.000000 for every
     target in that case. The passthrough assertion at the bottom of this file is
     what would catch it here.
  2. Even with a control pool the CLI draws a RANDOM basal cell per row, so prediction row i
     would have no correspondence to source row i. This script drives model.predict_step
     directly with ctrl_cell_emb = the test zarr's frame-0 cells IN ORDER, which is what
     lets the output be row-aligned with every other arm's.
  3. With embed_key=X_hvg the model's LATENT already is the gene space and its gene_decoder
     was never trained, because that loss is gated on `pert_cell_counts` being in the batch
     and it never fires. Taking the decoder output gives gene-uncorrelated predictions
     ( measured profile Pearson 0.007) while training looks perfectly converged. So
     STATE_USE_LATENT defaults to 1.

Writes the same three adatas eval_fm_morphogen.py writes, in the test zarr's row order, so
score_model_arms_v3.py scores STATE through the identical code path with no special case.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch
import zarr

REPO = os.path.dirname(os.path.abspath(__file__))
DATA = MP.DS
TEST_Z = os.environ["STATE_TEST_Z"]
STATE_DIR = os.environ["STATE_OUT"]
MD = os.environ.get("STATE_MD", f"{STATE_DIR}/run/morphogen")
CKPT = os.environ.get("STATE_CKPT", f"{MD}/checkpoints/final.ckpt")
PRED_DIR = os.environ["STATE_PRED_DIR"]
USE_LATENT = os.environ.get("STATE_USE_LATENT", "1") == "1"
BG_OF = {"p1": "NGN2", "p2": "NGN2", "p3": "NGN2", "p4": "ASCL1", "p5": "ASCL1"}

from state.tx.models.state_transition import StateTransitionPerturbationModel  # noqa: E402

model = StateTransitionPerturbationModel.load_from_checkpoint(CKPT)
model.eval()
dev = next(model.parameters()).device
SET_LEN = getattr(model, "cell_sentence_len", 256)
uses_batch = getattr(model, "batch_encoder", None) is not None
print(f"loaded {CKPT} | device={dev} set_len={SET_LEN} batch_encoder={uses_batch} "
      f"use_latent={USE_LATENT}", flush=True)

pert_map = torch.load(f"{STATE_DIR}/pert_features.pt", map_location="cpu",
                      weights_only=False)
_run_pert = f"{MD}/pert_onehot_map.pt"
if os.path.exists(_run_pert):
    # the run writes back the feature map it actually trained with; a mismatch would
    # silently condition inference on a different vector than training used
    rm = torch.load(_run_pert, weights_only=False)
    for k in rm:
        if k in pert_map:
            assert np.allclose(np.asarray(pert_map[k], dtype=np.float32),
                               np.asarray(rm[k], dtype=np.float32), atol=1e-6), \
                f"perturbation feature mismatch for {k}"
_bm = f"{MD}/batch_onehot_map.torch"
batch_map = torch.load(_bm, map_location="cpu", weights_only=False) if os.path.exists(_bm) else {}


def onehot_idx(v):
    if torch.is_tensor(v) and v.ndim == 1:
        return int(torch.argmax(v).item())
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return int(v.argmax())
    return int(v)


bidx = {str(k): onehot_idx(v) for k, v in batch_map.items()} if batch_map else {}
print(f"batch map: {bidx}", flush=True)


@torch.no_grad()
def predict(X, pert_label, bg):
    assert pert_label in pert_map, f"perturbation '{pert_label}' is not in pert_features.pt"
    vec = torch.as_tensor(np.asarray(pert_map[pert_label], dtype=np.float32)).float()
    out = np.empty_like(X)
    for s in range(0, len(X), SET_LEN):
        e = min(s + SET_LEN, len(X))
        w = e - s
        batch = {"ctrl_cell_emb": torch.tensor(X[s:e], dtype=torch.float32, device=dev),
                 "pert_emb": vec.unsqueeze(0).repeat(w, 1).to(dev),
                 "pert_name": [pert_label] * w}
        if uses_batch:
            if bg not in bidx:
                raise SystemExit(f"background '{bg}' is not in the batch map {list(bidx)}")
            batch["batch"] = torch.full((w,), bidx[bg], dtype=torch.long, device=dev)
        bo = model.predict_step(batch, batch_idx=0, padded=False)
        p = bo["preds"] if USE_LATENT else (bo.get("pert_cell_counts_preds") or bo["preds"])
        p = p.detach().cpu().numpy().astype(np.float32)
        assert p.shape == (w, X.shape[1]), f"prediction shape {p.shape} != {(w, X.shape[1])}"
        out[s:e] = p
    return out


def main():
    z = zarr.open(TEST_Z, mode="r")
    v = np.asarray(z["video"][:], dtype=np.float32)
    gf = np.char.decode(z["growth_factor"][:], "utf-8")
    pl = np.char.decode(z["real_cell_type"][:], "utf-8")
    assert (pl[:, 0] == pl[:, 1]).all(), "a test pair crosses two plates"

    gen = np.zeros_like(v[:, 1, :])
    groups = pd.DataFrame({"c": gf[:, 1], "p": pl[:, 1]}).groupby(["c", "p"]).groups
    for n, ((cc, p), idx) in enumerate(groups.items()):
        idx = np.asarray(idx)
        X = v[idx, 0, :]
        gen[idx] = predict(X, f"to_{cc}", BG_OF[p])
        if n % 20 == 0:
            print(f"  {n}/{len(groups)} groups", flush=True)

    # the check that detects a passthrough of the input
    if float(np.abs(gen - v[:, 0, :]).max()) == 0.0:
        sys.exit("PASSTHROUGH: every prediction is identical to its input cell")
    print(f"|pred - source| mean {float(np.abs(gen - v[:, 0, :]).mean()):.4f}", flush=True)

    os.makedirs(PRED_DIR, exist_ok=True)
    o = pd.DataFrame({"condition": gf[:, 1], "real_cell_type": pl[:, 1]})
    oc = pd.DataFrame({"condition": gf[:, 0], "real_cell_type": pl[:, 0]})
    ad.AnnData(X=gen, obs=o.copy()).write(f"{PRED_DIR}/morphogen_test_generated_adata.h5ad")
    ad.AnnData(X=v[:, 1, :], obs=o.copy()).write(f"{PRED_DIR}/morphogen_test_true_adata.h5ad")
    ad.AnnData(X=v[:, 0, :], obs=oc).write(f"{PRED_DIR}/morphogen_test_ctrl_adata.h5ad")
    print(f"wrote three adatas to {PRED_DIR}, {gen.shape}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
