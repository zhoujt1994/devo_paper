"""Helper module of the Devo inference step 7 of methods/4b_02_zebrafish_training_and_predictions.md and step 1 of methods/4b_05_zebrafish_tissue_defects.md (imported by infer_devo_v3.py and infer_devo_tc.py).

It sets the DEVO_* environment before the Devo package is imported, builds the model from a checkpoint, resolves the
conditioning embeddings from the same tables that the Devo data loader reads, and runs one source -> target generation.
It is the part of the inference helper of the organoid experiments that the zebrafish chain uses (environment, model,
conditioning, one step); the cell-type classifier and the atlas loaders of that helper are not included.

Conventions of the Devo package:
  * conditioning tensors are [B, 2*in_dim]: source in [:, :in_dim], target in [:, in_dim:]; stage_u is [B, 2]
  * embedding keys: f"{sp}_disease_{v}", f"{sp}_growth_factor_{v}", f"{sp}_species_{sp}", f"{sp}_drug_{v}";
    stage and u use f"{sp}_{stage}"
  * `frame` is never read by the model; it is passed for API compatibility only
  * the number of flow-matching sampling steps comes from DEVO_FM_STEPS (default 100); the num_steps argument is
    used by the diffusion sampler only

Inputs:  $DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_{stage,disease,growth_factor,species,drug}.tsv (Devo data folder;
         override the folder with ZSCAPE_DEVO_DATASETS, single tables with DEVO_*_EMBED_PATH), the stage u table (DEVO_STAGE_U_PATH)
Outputs: none (functions only)
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
import zscape_common as ZC

DS = ZC.DEVO_DS


# ------------------------------------------------------------------ environment / model
def setup_env(arm_env=None, stage_u_path=None):
    """Set DEVO_* flags BEFORE devo is imported / the model is built.

    arm_env: an env string ("A=1;B=2") or a dict. Per-model flags are cleared first so that an
    inherited variable cannot leak in.
    """
    for k in ("DEVO_NO_TEXT_EMBED", "DEVO_NO_U_EMBED", "DEVO_NO_DELTA_U",
              "DEVO_DELTA_U_COND", "DEVO_STAGE_EMBED_PATH", "DEVO_SPECIES_EMBED_PATH",
              "DEVO_GF_EMBED_PATH", "DEVO_DISEASE_EMBED_PATH", "DEVO_ZINB_EMIT",
              "DEVO_FM", "DEVO_SCM", "DEVO_BATCH_KEY_PRE", "DEVO_ZSCORE_STATS",
              "DEVO_P_STAGE_TEXT_DROP", "DEVO_P_STAGE_U_DROP", "DEVO_P_DELTA_U_DROP"):
        os.environ.pop(k, None)
    if stage_u_path:
        os.environ["DEVO_STAGE_U_PATH"] = stage_u_path
    if arm_env:
        items = (arm_env.items() if isinstance(arm_env, dict)
                 else (kv.split("=", 1) for kv in arm_env.split(";") if kv.strip()))
        for k, v in items:
            os.environ[str(k).strip()] = str(v).strip()
    return dict(os.environ)


def build_model(ckpt, flow_matching=True, source_cond_mode="isolated",
                delta_u_cond=True, gene_size=1925):
    """Build the model and load the weights. strict=False tolerates training-only keys
    (ZINB heads, CFG null-source tokens)."""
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

    def __init__(self, llm="GPT", species="human"):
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
        u = pd.read_csv(os.environ["DEVO_STAGE_U_PATH"], sep="\t", index_col=0)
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
            # unused by the model (no reference to model_kwargs['frame']);
            # supplied for sample_next_frame's API only.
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
