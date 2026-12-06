#!/usr/bin/env python
"""Cell generation with InstructCell (zjunlp/InstructCell-chat), used as released (step 3 of methods/2_11_baselines_text_generators.md).

InstructCell emits integer counts over its own vocabulary of 18,961 gene symbols (exp_log/gene_vocab.npy of
the InstructCell repository), conditioned on a text prompt and on the metadata of one exemplar cell. One cell
is generated per (cell type, day) group of data/<species>_c2s_gt_adata.h5ad and per prompt template (N_IC = 1,
three templates, so 3 cells per group), with do_sample, top_p 0.95, top_k 50, at most 256 new tokens. The
exemplar metadata is the obs row of one cell of the corpus, chosen with default_rng(0) (in the paper's mouse
run: day E12.5, cell type branchial arch epithelium, organism Mus musculus). With CT_MODE=all the prompt names
the stage only. The sampling of the language model is not seeded.

Env: SPECIES=mouse|human  CT_MODE=ct|all  PROMPTS=1,2,3  GPU=0  N_IC=1
     INSTRUCTCELL_REPO = checkout of https://github.com/zjunlp/InstructCell (must be set)
Input   work/baselines/textgen/data/<species>_c2s_gt_adata.h5ad, data/<species>_c2s_train_raw.h5ad
Output  work/baselines/textgen/[allct/]IC_res_<SPECIES>_prompt_<K>.pkl   { prompt string: count vector[18961] }
One GPU.
"""
import os, sys, pickle, numpy as np, anndata as ad, scanpy as sc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
import tg_paths as TGP  # noqa: E402

SPECIES = os.environ.get("SPECIES", "mouse")
CT_MODE = os.environ.get("CT_MODE", "ct")   # "ct" = per cell_type; "all" = stage-only (cell_type="all")
PROMPTS = [int(x) for x in os.environ.get("PROMPTS", "1,2,3").split(",")]
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GPU", "0")
N_IC = int(os.environ.get("N_IC", "1"))
sys.path.insert(0, TGP.INSTRUCTCELL_REPO)

HERE = str(TGP.TG)
DATA = str(TGP.TG_DATA)
IC_VOCAB = TGP.IC_VOCAB
ORGANOIDS = {"intestine", "lung", "pancreas", "brain"}
EMBRYO = "human organoid" if SPECIES in ORGANOIDS else {"mouse": "mouse embryo", "human": "human embryo"}[SPECIES]
CORPUS = "organoid" if SPECIES in ORGANOIDS else SPECIES   # exemplar source
PROMPT_TEMPLATES = ({
    1: "{ct} observed in {day}",
    2: "{ct} present in {day}",
    3: "{ct} sampled from {day}",
} if SPECIES in ORGANOIDS else {
    1: "{ct} observed during embryonic development stage {day}",
    2: "{ct} present in embryo at developmental stage {day}",
    3: "{ct} in the embryonic development stage {day}",
})


def main():
    from mmllm.module import InstructCell

    gene_vocab = np.load(IC_VOCAB, allow_pickle=True)
    gt = ad.read_h5ad(f"{DATA}/{SPECIES}_c2s_gt_adata.h5ad")
    groups = [(str(c), str(d)) for c, d in zip(gt.obs.cell_type, gt.obs.day)]
    if CT_MODE == "all":
        groups = [("all", d) for d in sorted(set(d for _, d in groups))]
        print(f"[allct] stage-only IC generation: {len(groups)} stages, cell_type='all'", flush=True)
    mg = int(os.environ.get("MAX_GROUPS", "0"))
    if mg:
        groups = groups[:mg]; print(f"[smoke] limited to {mg} groups", flush=True)

    # exemplar cell metadata from the species corpus (IC.predict only needs the obs
    # dict; its generation emits over its own fixed 18961-gene vocab, so no gene
    # alignment of the exemplar is required; this avoids unify_gene_features uppercase dups).
    corp = sc.read_h5ad(f"{DATA}/{CORPUS}_c2s_train_raw.h5ad")
    rng = np.random.default_rng(0)
    k = int(rng.integers(0, corp.n_obs))
    sc_metadata = {kk: str(vv) for kk, vv in corp[k, :].obs.iloc[0].to_dict().items()}
    print(f"[IC/{SPECIES}] groups={len(groups)} vocab={len(gene_vocab)} exemplar_obs={sc_metadata}", flush=True)

    model = InstructCell.from_pretrained("zjunlp/InstructCell-chat")

    modedir = HERE if CT_MODE == "ct" else f"{HERE}/allct"
    os.makedirs(modedir, exist_ok=True)
    for K in PROMPTS:
        out_path = f"{modedir}/IC_res_{SPECIES}_prompt_{K}.pkl"
        res = pickle.load(open(out_path, "rb")) if os.path.exists(out_path) else {}
        tmpl = PROMPT_TEMPLATES[K]
        for gi, (ct, day) in enumerate(groups):
            key = tmpl.format(ct=ct, day=day)
            if key in res:
                continue
            prompt = (f"Hi, I lack the expertise to generate the profiles myself. "
                      f"Could you please generate a single-cell gene profile for a {EMBRYO}, "
                      f"specifically {key} , using the 10xGenomics (GemCode Technology Platform) method?")
            vecs = []
            for _ in range(N_IC):
                r = model.predict(prompt, sc_metadata=sc_metadata, do_sample=True,
                                  top_p=0.95, top_k=50, max_new_tokens=256)
                cell = r.get("cell")
                if cell is not None:
                    vecs.append(np.asarray(cell, dtype=np.float64))
            if vecs:
                res[key] = np.mean(vecs, 0)
            if (gi + 1) % 20 == 0:
                pickle.dump(res, open(out_path, "wb"))
                print(f"[IC/{SPECIES}] p{K}: {gi+1}/{len(groups)} -> {out_path}", flush=True)
        pickle.dump(res, open(out_path, "wb"))
        print(f"[IC/{SPECIES}] p{K} done: {len(res)} groups -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
