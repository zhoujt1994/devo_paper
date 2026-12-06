"""Latent projection of the CellFlow-pca and CellFlow-vae models at inference (helper module; one implementation,
imported by inference/cellflow_mouse_zarr_infer.py and inference/rollout_baseline.py).

_projection(space) returns (encode, decode, sample_rep). The pca and vae models flow-match in a latent space, so the
source cells are encoded before `predict` and the prediction is decoded back to the 1,925 genes.

Env     CF_BASIS       pickle with the PCA basis ({mean, components}) that training wrote (<prefix>_PCABASIS.pkl).
                       If the variable is unset or the file is absent, the basis is refit from the training zarr
                       (capped pool; this is NOT the pool that training fitted its basis on).
        CF_VAEPARAMS   pickle with the VAE parameters and scaler that training wrote (<prefix>_VAEPARAMS.pkl); required for vae.
        CF_NO_CLIP=1   do not clip the decoded values at 0. The gene-space model is never clipped; with this switch
                       the three spaces are emitted on the same support. The benchmark predictions use CF_NO_CLIP=1.
        CF_BALANCED, CF_PER_SPECIES   pool of the refit (only used when the basis file is absent).

The projection must be the one of the checkpoint that is decoded: a basis or a VAE of another run gives a well-formed
gene matrix that is wrong, without any error. The path in use is therefore printed.
"""
import os

import numpy as np

_NOCLIP = os.environ.get("CF_NO_CLIP", "0").strip() == "1"
def _mclip(v):
    import numpy as _np
    return v if _NOCLIP else _np.clip(v, 0, None)


def _projection(space):
    """(encode, decode, sample_rep) for a latent space."""
    import os as _os
    if space == "gene":
        f = lambda A: A                                                   # noqa: E731
        return f, f, "X"
    if space == "pca":
        import pickle
        from sklearn.decomposition import PCA
        from baseline_data import load_otv4_species_frames, species_caps
        basis = _os.environ.get("CF_BASIS", "")
        if basis and _os.path.exists(basis):
            print(f"[projection] PCA basis <- {basis}", flush=True)
            with open(basis, "rb") as fh:
                b = pickle.load(fh)
            mean, comp = b["mean"], b["components"]
            enc = lambda X: ((X.astype(np.float32) - mean) @ comp.T).astype(np.float32)   # noqa: E731
            dec = lambda Z: _mclip(Z @ comp + mean).astype(np.float32)          # noqa: E731
            return enc, dec, "X_pca"
        bal = _os.environ.get("CF_BALANCED", "0") == "1"
        caps = species_caps(int(_os.environ.get("CF_PER_SPECIES", 26000))) if bal else None
        Xs = []
        for sp in ["mouse", "zebrafish", "human"]:
            for fr in load_otv4_species_frames(sp, caps[sp] if bal else 2000, alltime=True):
                Xs.append(fr["X"])
        Xg = np.vstack(Xs).astype(np.float32)
        mean = Xg.mean(0, keepdims=True).astype(np.float32)
        pca = PCA(n_components=100, random_state=0).fit(Xg - mean)
        enc = lambda X: pca.transform(X.astype(np.float32) - mean).astype(np.float32)     # noqa: E731
        dec = lambda Z: _mclip(pca.inverse_transform(Z) + mean).astype(np.float32)  # noqa: E731
        return enc, dec, "X_pca"
    # vae: the latent is learned, so it cannot be re-derived; the stored parameters are required.
    import pickle
    import jax.numpy as jnp
    import cellflow_vae_defs as VD
    _vp = _os.environ.get("CF_VAEPARAMS", "")
    if not _vp:
        raise RuntimeError("CF_VAEPARAMS must name the <prefix>_VAEPARAMS.pkl file of the checkpoint that is decoded")
    print(f"[projection] VAE params <- {_vp}", flush=True)
    with open(_vp, "rb") as fh:
        st = pickle.load(fh)
    model = VD.make_model(st["lat"])
    mu_, sc_ = st["scaler_mean"], st["scaler_scale"]

    def enc(X):
        xs = ((X.astype(np.float32) - mu_) / sc_).astype(np.float32)
        m, _ = model.apply({"params": st["params"]}, jnp.asarray(xs), method=model.encode)
        return np.asarray(m, dtype=np.float32)

    def dec(Z):
        xs = np.asarray(model.apply({"params": st["params"]}, jnp.asarray(Z), method=model.decode))
        return _mclip(xs * sc_ + mu_).astype(np.float32)
    return enc, dec, "X_vae"
