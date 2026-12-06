#!/usr/bin/env python
"""Shared code of the disease organoid steps (module; glioblastoma and ASD chains: methods/3_05_glioblastoma_organoids.md to 3_08_asd_token_effect.md).

It holds the locations of the disease atlas files, the atlas loaders (`load_atlas`, `load_atlas_meta`, `atlas_split_masks`),
and helpers that build a Devo model and its conditioning in the same way for every generator (`setup_env`, `build_model`,
`Cond`, `one_step`), plus a cell-type classifier (`CTClassifier`, `proportions`).

Scale convention of `load_atlas`. The matrix of the processed disease atlas is log1p(counts scaled to 10,000 per cell) with
the total taken over the 14,323 genes of the atlas, and then subset to the 1,925 panel genes. `load_atlas` converts it to the
scale of the model, log1p(counts scaled to 10,000 over the 1,925 panel genes), with organoid_common.to_model_space (exact: one
constant per cell). Every step of this repository uses the converted matrix.

Conventions of the Devo package that the helpers rely on:
  * conditioning tensors are [B, 2*in_dim]: source in [:, :in_dim], target in [:, in_dim:]; stage_u is [B, 2];
  * embedding keys: f"{sp}_disease_{v}", f"{sp}_growth_factor_{v}", f"{sp}_species_{sp}", f"{sp}_drug_{v}", and stage and u use
    f"{sp}_{stage}" without a slot name;
  * `frame` is not read by the model; it is passed for the call signature only;
  * the number of flow-matching sampling steps comes from DEVO_FM_STEPS (default 100).

Inputs
  WORK/organoid_disease/atlases/disease_atlas_processed.h5ad   disease atlas, panel genes (same folder as organoid_common.DD)
  WORK/organoid_disease/atlases/disease_atlas_meta.csv         cell table (data_prep/prep_disease_atlas_meta.py)
  WORK/organoid_disease/atlases/splits_disease_atlas.npz       cell split of the atlas (used by `atlas_split_masks` only)
  gene panel filtered_genes.npy (path of organoid_common.GENE_LIST_PATH)
  conditioning tables of the Devo package (GPT_embeddings_*.tsv, stage_U_label_v2.tsv): folder DEVO_DATASETS_DIR
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import WORK

import organoid_common as _OC

HERE = os.path.dirname(os.path.abspath(__file__))
# folder of the conditioning tables that the Devo package reads (its `datasets` folder); set DEVO_DATASETS_DIR
DS = os.environ.get("DEVO_DATASETS_DIR", str(WORK / "embryo" / "datasets"))
ATLAS_DIR = _OC.DD

ATLAS_H5AD = f"{ATLAS_DIR}/disease_atlas_processed.h5ad"
ATLAS_META = f"{ATLAS_DIR}/disease_atlas_meta.csv"
ATLAS_SPLIT = f"{ATLAS_DIR}/splits_disease_atlas.npz"
GENES = _OC.GENE_LIST_PATH
STAGE_U_V2 = f"{DS}/stage_U_label_v2.tsv"

LONG_STAGE = "organoid culture long"
SPECIES = "human"

# Diseases without training pairs in the disease training set, and the seven diseases with pairs.
HELD_OUT = ["Autism spectrum disorder", "Glioblastoma", "Myotonic dystrophy"]
TRAINED = ["Schizophrenia", "Amyotrophic Lateral Sclerosis", "Alzheimer's diseases",
           "Fragile-X syndrome", "Microcephaly", "Neuronal heterotopia",
           "Pitt-hopkins syndrome"]

# disease2 (label in the cell table) -> display name
DISEASE2_TO_DISPLAY = {
    "healthy": "healthy", "schizophrenia": "Schizophrenia",
    "myotonic_dystrophy": "Myotonic dystrophy",
    "neuronal_heterotopia": "Neuronal heterotopia", "microcephaly": "Microcephaly",
    "AD": "Alzheimer's diseases", "fragile_x": "Fragile-X syndrome",
    "ASD": "Autism spectrum disorder",
    "ALS/FTD": "Amyotrophic Lateral Sclerosis", "corrected": "corrected",
    "glioblastoma": "Glioblastoma", "pitt_hopkins": "Pitt-hopkins syndrome",
}
# Publication that supplies the healthy control of the same study. Glioblastoma has none.
CONTROL_PUB = {
    "Autism spectrum disorder": "Li, 2023",
    "Glioblastoma": None,                       # <- no within-study control exists
    "Myotonic dystrophy": "Morelli, 2022",
    "Schizophrenia": "Notaras, 2022",
    "Amyotrophic Lateral Sclerosis": "Szebenyi, 2021",
    "Alzheimer's diseases": "Vanova, 2023",
    "Fragile-X syndrome": "Kang, 2021",
    "Microcephaly": "Wang, 2020",
    "Neuronal heterotopia": "Jabali, 2022",
    "Pitt-hopkins syndrome": "Papes, 2022",
}
# Jacob 2019 GBM: 'Tumor' is primary tumour tissue, not organoid.
GBM_ORGANOID_CONDITIONS = ["2wk", "8wk", "24wk"]


# ------------------------------------------------------------------ environment / model
def setup_env(arm_env=None, stage_u_path=STAGE_U_V2):
    """Set DEVO_* flags BEFORE devo is imported / the model is built.

    arm_env: an environment string ("A=1;B=2") or a dict. The per-model flags are cleared first, so that
    a variable inherited from the caller cannot change the model.
    """
    for k in ("DEVO_NO_TEXT_EMBED", "DEVO_NO_U_EMBED", "DEVO_NO_DELTA_U",
              "DEVO_DELTA_U_COND", "DEVO_STAGE_EMBED_PATH", "DEVO_SPECIES_EMBED_PATH",
              "DEVO_GF_EMBED_PATH", "DEVO_DISEASE_EMBED_PATH", "DEVO_ZINB_EMIT",
              "DEVO_FM", "DEVO_SCM", "DEVO_BATCH_KEY_PRE", "DEVO_ZSCORE_STATS",
              "DEVO_P_STAGE_TEXT_DROP", "DEVO_P_STAGE_U_DROP", "DEVO_P_DELTA_U_DROP"):
        os.environ.pop(k, None)
    os.environ["DEVO_STAGE_U_PATH"] = stage_u_path
    if arm_env:
        items = (arm_env.items() if isinstance(arm_env, dict)
                 else (kv.split("=", 1) for kv in arm_env.split(";") if kv.strip()))
        for k, v in items:
            os.environ[str(k).strip()] = str(v).strip()
    return dict(os.environ)


def build_model(ckpt, flow_matching=True, source_cond_mode="isolated",
                delta_u_cond=True, gene_size=1925):
    """Build the model as inference/organoid_infer.py does. strict=False tolerates keys that exist
    only during training (ZINB heads, null-source tokens)."""
    import torch
    from devo.script_util import get_default_args
    from devo.model import get_models
    from devo.diffusion import create_diffusion
    from devo.helper import dist_util
    from devo import sample_utils as _su

    if os.environ.get("DEVO_FM", "").lower() == "false":
        flow_matching = False
    if os.environ.get("DEVO_DELTA_U_COND", "").lower() == "false":
        delta_u_cond = False
    if os.environ.get("DEVO_SCM"):
        source_cond_mode = os.environ["DEVO_SCM"]

    a = get_default_args()
    a.update({"gene_size": gene_size, "hidden_sizes": 2048, "num_heads": 8,
              "num_layers": 3, "tahoe": False, "llama": False, "llm_model": "GPT",
              "source_cond_mode": source_cond_mode})
    if delta_u_cond:
        a["delta_u_cond"] = True
    model = get_models(a).to(dist_util.dev())
    dkw = {"timestep_respacing": ""}
    if flow_matching:
        dkw["flow_matching"] = True
    diffusion = create_diffusion(**dkw)
    sd = dist_util.load_state_dict(ckpt, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  [load] {os.path.basename(ckpt)} missing={len(missing)} "
          f"unexpected={len(unexpected)}"
          + (f"  MISSING_EX={missing[:4]}" if missing else ""), flush=True)
    _su.attach_zinb_head(model, sd)
    model.eval()
    return model, diffusion


# ------------------------------------------------------------------ conditioning
class Cond:
    """Resolve conditioning embeddings for arbitrary (stage, gf, disease, drug) combos.

    Reads the SAME tables devo/dataset.py reads, honouring the same env overrides, so an
    arm evaluated here is conditioned exactly as it was trained.
    """

    def __init__(self, llm="GPT", species=SPECIES):
        self.sp = species
        g = lambda e, d: (os.environ.get(e, "").strip() or d)
        self.stage = pd.read_csv(g("DEVO_STAGE_EMBED_PATH", f"{DS}/{llm}_embeddings_stage.tsv"),
                                 sep="\t", index_col=0)
        self.dis = pd.read_csv(g("DEVO_DISEASE_EMBED_PATH", f"{DS}/{llm}_embeddings_disease.tsv"),
                               sep="\t", index_col=0)
        self.gf = pd.read_csv(g("DEVO_GF_EMBED_PATH", f"{DS}/{llm}_embeddings_growth_factor.tsv"),
                              sep="\t", index_col=0)
        self.spc = pd.read_csv(g("DEVO_SPECIES_EMBED_PATH", f"{DS}/{llm}_embeddings_species.tsv"),
                               sep="\t", index_col=0)
        self.drug = pd.read_csv(f"{DS}/{llm}_embeddings_drug.tsv", sep="\t", index_col=0)
        u = pd.read_csv(os.environ.get("DEVO_STAGE_U_PATH", STAGE_U_V2), sep="\t", index_col=0)
        self.u = {k: float(v) for k, v in zip(u.index, np.asarray(u.iloc[:, 0]).ravel())}

    def _row(self, df, key, what):
        if key not in df.index:
            raise KeyError(f"{what} key not found: {key!r}")
        v = df.loc[key]
        return np.asarray(v.values if hasattr(v, "values") else v, dtype=np.float32).ravel()

    def stage_emb(self, stage):
        return self._row(self.stage, f"{self.sp}_{stage}", "stage")

    def stage_u(self, stage):
        k = f"{self.sp}_{stage}"
        if k not in self.u:
            raise KeyError(f"stage_u key not found: {k!r}")
        return float(self.u[k])

    def disease_emb(self, d):
        return self._row(self.dis, f"{self.sp}_disease_{d}", "disease")

    def gf_emb(self, g):
        return self._row(self.gf, f"{self.sp}_growth_factor_{g}", "growth_factor")

    def species_emb(self):
        return self._row(self.spc, f"{self.sp}_species_{self.sp}", "species")

    def drug_emb(self, d="none"):
        return self._row(self.drug, f"{self.sp}_drug_{d}", "drug")

    def pair(self, n, src_stage, tgt_stage, src_disease, tgt_disease,
             src_gf, tgt_gf, drug="none", device="cuda"):
        """Build the [B, 2*in_dim] conditioning dict for a single source->target step.

        gf may be a per-cell array (length n) or a scalar label.
        """
        import torch
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        tile = lambda v: np.repeat(v[None, :], n, axis=0)

        def gf_mat(g):
            if isinstance(g, (list, np.ndarray, pd.Series)):
                g = np.asarray(g, dtype=str)
                assert len(g) == n, f"gf array length {len(g)} != n {n}"
                cache = {u: self.gf_emb(u) for u in np.unique(g)}
                return np.stack([cache[x] for x in g])
            return tile(self.gf_emb(g))

        st_s, st_t = tile(self.stage_emb(src_stage)), tile(self.stage_emb(tgt_stage))
        di_s, di_t = tile(self.disease_emb(src_disease)), tile(self.disease_emb(tgt_disease))
        sp = tile(self.species_emb())
        dr = tile(self.drug_emb(drug))
        u = np.stack([np.full(n, self.stage_u(src_stage)),
                      np.full(n, self.stage_u(tgt_stage))], axis=1)
        return {
            "stage":        t(np.concatenate([st_s, st_t], axis=1)),
            "stage_u":      t(u),
            "species":      t(np.concatenate([sp, sp], axis=1)),
            "growthfactor": t(np.concatenate([gf_mat(src_gf), gf_mat(tgt_gf)], axis=1)),
            "disease":      t(np.concatenate([di_s, di_t], axis=1)),
            "drug":         t(np.concatenate([dr, dr], axis=1)),
            # not read by the model; supplied for the signature of sample_next_frame only
            "frame":        __import__("torch").zeros(2 * n, dtype=torch.long, device=device),
        }


def one_step(model, diffusion, x_src, cond, num_steps=1000, batch=2048):
    """Single source->target generation. Chunked so 40k-cell calls fit on one GPU."""
    import torch
    outs = []
    n = x_src.shape[0]
    for i in range(0, n, batch):
        j = min(i + batch, n)
        sub = {k: (v[i:j] if k != "frame" else v[: 2 * (j - i)]) for k, v in cond.items()}
        from devo.sample_utils import sample_next_frame
        with torch.no_grad():
            y = sample_next_frame(model=model, prev_frame=x_src[i:j], condition=sub,
                                  diffusion=diffusion, num_steps=num_steps, use_ddim=True)
        outs.append(y.detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


# ------------------------------------------------------------------ cell-type assignment
class CTClassifier:
    """scale -> PCA-50 -> approximate-KNN majority vote, fitted on REAL labelled cells.

    Applied in the same way to real and to generated cells; its leave-self-out accuracy on the
    reference cells is the ceiling of every composition metric.
    """

    def __init__(self, n_pcs=50, k=20, seed=42):
        self.n_pcs, self.k, self.seed = n_pcs, k, seed

    def fit(self, X, labels):
        from sklearn.decomposition import PCA
        from pynndescent import NNDescent
        X = np.asarray(X, dtype=np.float32)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        self.pca = PCA(n_components=self.n_pcs, random_state=self.seed).fit(Z)
        P = self.pca.transform(Z).astype(np.float32)
        self.labels = np.asarray(labels, dtype=str)
        self.index = NNDescent(P, n_neighbors=max(self.k, 15), metric="euclidean",
                               random_state=self.seed)
        self.index.prepare()
        return self

    def _embed(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mu) / self.sd
        return self.pca.transform(Z).astype(np.float32)

    def predict(self, X, exclude_self=False):
        from collections import Counter
        idx, _ = self.index.query(self._embed(X), k=self.k + (1 if exclude_self else 0))
        if exclude_self:
            idx = idx[:, 1:]
        lab = self.labels[idx]
        return np.array([Counter(r).most_common(1)[0][0] for r in lab])

    def self_accuracy(self, X, y):
        """Leave-self-out accuracy on the reference cells = the metric's ceiling."""
        p = self.predict(X, exclude_self=True)
        return float((p == np.asarray(y, dtype=str)).mean())


def proportions(labels, vocab):
    """Composition vector over a FIXED vocabulary (missing types are 0, not absent)."""
    labels = np.asarray(labels, dtype=str)
    n = max(len(labels), 1)
    return pd.Series({c: float((labels == c).sum()) / n for c in vocab})


# ------------------------------------------------------------------ atlas loading
def load_atlas_meta():
    m = pd.read_csv(ATLAS_META, low_memory=False)
    m["pub"] = m["publication"].astype(str).str.replace("\n", " ", regex=False).str.strip()
    m["disease_display"] = m["disease2"].map(DISEASE2_TO_DISPLAY)
    return m


def atlas_split_masks(obs_names):
    """obs_names order must match the h5ad. Returns {split: boolean mask}."""
    d = np.load(ATLAS_SPLIT, allow_pickle=True)
    pos = pd.Series(np.arange(len(obs_names)), index=np.asarray(obs_names, dtype=str))
    out = {}
    for s in ("train", "val", "test"):
        names = np.asarray(d[s], dtype=str)
        hit = pos.reindex(names).dropna().astype(int).values
        mask = np.zeros(len(obs_names), dtype=bool)
        mask[hit] = True
        out[s] = mask
        if len(hit) != len(names):
            print(f"  [split] WARN {s}: {len(names) - len(hit)} of {len(names)} "
                  f"obs_names not found in the h5ad", flush=True)
    return out


def _to_model_quiet(OC, X):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return OC.to_model_space(X, where="disease atlas")


def load_atlas(cols=("disease2", "annot_level_2_plus", "publication", "condition")):
    """Full atlas as AnnData with X dense float32 (409,277 x 1,925 ~ 3.1 GB)."""
    import scanpy as sc
    a = sc.read_h5ad(ATLAS_H5AD)
    if hasattr(a.X, "toarray"):
        a.X = a.X.toarray()
    a.X = np.asarray(a.X, dtype=np.float32)
    # Model scale. The atlas X is log1p(counts scaled to 10,000) normalised over the 14,323 genes of the atlas and
    # then subset to the 1,925 panel genes, so expm1 of a cell sums to about 980 instead of 10,000. The conversion
    # (one constant per cell) is exact and leaves an already converted matrix unchanged.
    for _i in range(0, a.n_obs, 50000):
        a.X[_i:_i + 50000] = np.asarray(_OC.to_model_space(a.X[_i:_i + 50000], where="disease atlas")
                                        if _i == 0 else
                                        _to_model_quiet(_OC, a.X[_i:_i + 50000]), dtype=np.float32)
    _rs = np.expm1(a.X[::997].astype(np.float64)).sum(1)
    assert np.allclose(_rs, _OC.NORM_TARGET, rtol=1e-3), (_rs.min(), _rs.max())
    print(f"  [atlas] X on the model scale: expm1 row sum = {_rs.mean():.1f} on {len(_rs)} sampled cells",
          flush=True)
    a.var_names = np.load(GENES, allow_pickle=True).astype(str)
    m = load_atlas_meta()
    if len(m) == a.n_obs:
        for c in ("pub", "disease_display", "condition", "annot_level_2_plus", "disease2"):
            if c in m.columns:
                a.obs[c] = m[c].values
    return a
