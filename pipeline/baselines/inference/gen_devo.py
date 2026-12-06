#!/usr/bin/env python
"""Cell generation with Cell2Sentence (C2S), zero-shot or fine-tuned (step 2 of methods/2_11_baselines_text_generators.md).

For every (cell type, day) group of data/<species>_c2s_gt_adata.h5ad and every one of three prompt templates,
N_CELLS = 16 cell sentences are sampled with `generate_cells_conditioned_on_cell_type` (n_genes 200,
do_sample, top_k 50, top_p 0.95, at most 384 new tokens, batch 32), so one group has 48 cells. A generated
sentence is filtered to the 1,925 gene names of the panel (upper case) and converted to expression with
expression = intercept + slope * log10(rank). With CT_MODE=all the prompt names the stage only (cell type
"all"): these cells are the population prediction of the model for that stage.

Slope and intercept: for the embryo data they are fitted once on 1,024 cells of the mouse corpus (random
generator default_rng(0), normalize_total, log10(1+x)) and cached in bench/devo_transformation_metrics.csv
(values of the paper's run: slope -0.6392131192929672, intercept 1.661574476839577).
The sampling of the language model is not seeded, so a new run gives different cells.

The paper uses MODEL=zeroshot, SPECIES=mouse, with CT_MODE=ct and CT_MODE=all. The organoid branches and
MODEL=ft (a fine-tuned checkpoint under DEVO_FT_OUT) are kept for the other data sets and are not used by the
embryo benchmark.

Env: SPECIES=mouse|human  MODEL=zeroshot|ft  CT_MODE=ct|all  PROMPTS=1,2,3  N_CELLS=16  GPU=0  TAG=all
Input   work/baselines/textgen/data/<species>_c2s_gt_adata.h5ad, data/mouse_c2s_train_raw.h5ad (slope fit)
        model vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation (downloaded from Hugging Face)
Output  work/baselines/textgen/[allct/]regen_<SPECIES>_<MODEL>_<TAG>_pb.pkl   { prompt k: { group index: [N_CELLS x 1925] } }
The run can be repeated after an interruption: finished groups are read from the pkl. One GPU.
"""
import os, pickle, numpy as np, pandas as pd, anndata as ad
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
import tg_paths as TGP  # noqa: E402

SPECIES = os.environ.get("SPECIES", "mouse")
MODEL   = os.environ.get("MODEL", "zeroshot")
CT_MODE = os.environ.get("CT_MODE", "ct")   # "ct" = per cell_type; "all" = stage-only (cell_type="all")
N_CELLS = int(os.environ.get("N_CELLS", "16"))
PROMPTS = [int(x) for x in os.environ.get("PROMPTS", "1,2,3").split(",")]
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GPU", "0")
os.environ["WORLD_SIZE"] = "1"
TAG = os.environ.get("TAG", "all")

HERE = str(TGP.TG)
DATA = str(TGP.TG_DATA)
GT_PATH = f"{DATA}/{SPECIES}_c2s_gt_adata.h5ad"
FT_DIR = os.environ.get("DEVO_FT_OUT", f"{HERE}/ft_joint_devo")   # only for MODEL=ft
BASE = "vandijklab/C2S-Pythia-410m-cell-type-conditioned-cell-generation"
ORGANOIDS = {"intestine", "lung", "pancreas", "brain"}
ORGANISM = "Homo sapiens" if SPECIES in ORGANOIDS else {"mouse": "Mus musculus", "human": "Homo sapiens"}[SPECIES]
BENCH_DIR = f"{HERE}/bench"
# organoid `day` already encodes tissue+culture-day ("intestine organoid day 21")
PROMPT_TEMPLATES = ({
    1: "{ct} observed in {day}",
    2: "{ct} present in {day}",
    3: "{ct} sampled from {day}",
} if SPECIES in ORGANOIDS else {
    1: "{ct} observed during embryonic development stage {day}",
    2: "{ct} present in embryo at developmental stage {day}",
    3: "{ct} in the embryonic development stage {day}",
})


def ft_model_path():
    from transformers.trainer_utils import get_last_checkpoint
    if os.path.exists(os.path.join(FT_DIR, "config.json")):
        return FT_DIR
    ck = get_last_checkpoint(FT_DIR) if os.path.isdir(FT_DIR) else None
    if ck is None:
        raise SystemExit(f"no fine-tuned model/checkpoint under {FT_DIR}")
    return ck


def load_gt():
    gt = ad.read_h5ad(GT_PATH)
    X = np.asarray(gt.X.todense()) if hasattr(gt.X, "todense") else np.asarray(gt.X)
    genes = [g.upper() for g in gt.var_names]
    groups = [(str(ct), str(dy)) for ct, dy in zip(gt.obs.cell_type, gt.obs.day)]
    return X.astype(np.float64), genes, groups


def get_slope_intercept(vocab_list):
    """Compute (once) the log_rank->expression slope/intercept from the normalized
    corpus and cache to CSV. Replicates cell2sentence.benchmark_expression_conversion's
    core (that wrapper has an r_squared .item() bug in v1.2.0)."""
    import cell2sentence.utils as u, scanpy as sc
    from sklearn.linear_model import LinearRegression
    # ORGANOID zero-shot reconstructs with the target-INDEPENDENT C2S-tutorial calibration
    # (dominguez_conde immune tissue; slope -0.6757, intercept 2.2379) so it stays a true
    # zero-shot. Embryo zero-shot keeps its devo fit; fine-tuned keeps its corpus fit.
    if MODEL == "zeroshot" and SPECIES in ORGANOIDS:
        mdf = pd.read_csv(f"{BENCH_DIR}/c2s_tutorial_transformation_metrics.csv")
        return float(mdf.iloc[0]["slope"]), float(mdf.iloc[0]["intercept"])
    domain = "organoid" if SPECIES in ORGANOIDS else "devo"
    corpus = f"{DATA}/organoid_c2s_train_raw.h5ad" if SPECIES in ORGANOIDS else f"{DATA}/mouse_c2s_train_raw.h5ad"
    csv = f"{BENCH_DIR}/{domain}_transformation_metrics.csv"
    if not os.path.exists(csv):
        os.makedirs(BENCH_DIR, exist_ok=True)
        a = sc.read_h5ad(corpus)
        sc.pp.normalize_total(a); sc.pp.log1p(a, base=10)
        X = np.asarray(a.X.todense()) if hasattr(a.X, "todense") else np.asarray(a.X)
        rng = np.random.default_rng(0)
        X = X[rng.choice(X.shape[0], min(1024, X.shape[0]), replace=False)]
        ranks = u.sort_transcript_counts(X)
        bdf = u.get_benchmark_df(X, ranks)
        m = bdf["log_rank_normalized_expression"] < u.BASE10_THRESHOLD
        xv = bdf.loc[m, "log_rank_normalized_expression"].to_numpy().reshape(-1, 1)
        yv = bdf.loc[m, "normalized_expression"].to_numpy()
        reg = LinearRegression().fit(xv, yv)
        pd.DataFrame({"slope": [float(np.ravel(reg.coef_)[0])],
                      "intercept": [float(reg.intercept_)]}).to_csv(csv, index=False)
    mdf = pd.read_csv(csv)
    return float(mdf.iloc[0]["slope"]), float(mdf.iloc[0]["intercept"])


def generate(model_path, groups, vocab_list, slope, intercept):
    import cell2sentence as cs
    from cell2sentence.tasks import generate_cells_conditioned_on_cell_type
    from cell2sentence.utils import (post_process_generated_cell_sentences,
                                     reconstruct_expression_from_cell_sentence)
    csmodel = cs.CSModel(model_name_or_path=model_path, save_dir=f"{HERE}/gen_cache",
                         save_name=f"gen_{SPECIES}_{MODEL}")
    if "cuda" not in str(csmodel.device):
        raise RuntimeError(f"CUDA init failed -> device={csmodel.device}; aborting (would run on CPU).")
    modedir = HERE if CT_MODE == "ct" else f"{HERE}/allct"   # allct kept out of metrics globs
    os.makedirs(modedir, exist_ok=True)
    ckpt = f"{modedir}/regen_{SPECIES}_{MODEL}_{TAG}_pb.pkl"
    chunk = int(os.environ.get("CHUNK_GROUPS", "40"))
    out = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
    for k in PROMPTS:
        gd = out.get(k, {})
        todo = [gi for gi in range(len(groups)) if gi not in gd]
        if not todo:
            print(f"[{SPECIES}/{MODEL}] p{k}: all {len(groups)} done", flush=True); continue
        print(f"[{SPECIES}/{MODEL}] p{k}: {len(todo)}/{len(groups)} groups (resume)", flush=True)
        tmpl = PROMPT_TEMPLATES[k]
        for c0 in range(0, len(todo), chunk):
            gis = todo[c0:c0 + chunk]
            prompt_list = []
            for gi in gis:
                ct, day = groups[gi]
                prompt_list.extend([tmpl.format(ct=ct, day=day)] * N_CELLS)
            gen = generate_cells_conditioned_on_cell_type(
                csmodel=csmodel, cell_types_list=prompt_list, n_genes=200,
                organism=ORGANISM, inference_batch_size=32,
                max_num_tokens=int(os.environ.get("MAX_TOKENS", "384")),
                use_flash_attn=False, do_sample=True, top_k=50, top_p=0.95)
            vecs = np.zeros((len(gen), len(vocab_list)), dtype=np.float32)
            for i in range(len(gen)):
                pp, _ = post_process_generated_cell_sentences(
                    cell_sentence=gen[i], vocab_list=vocab_list,
                    replace_nonsense_string="NOT_A_GENE")
                pp = " ".join(pp).replace(" NOT_A_GENE", "")
                vecs[i] = reconstruct_expression_from_cell_sentence(
                    cell_sentence_str=pp, delimiter=" ", vocab_list=vocab_list,
                    slope=slope, intercept=intercept)
            for j, gi in enumerate(gis):
                gd[gi] = vecs[j * N_CELLS:(j + 1) * N_CELLS]
            out[k] = gd
            pickle.dump(out, open(ckpt, "wb"))
            print(f"[{SPECIES}/{MODEL}] p{k}: {len(gd)}/{len(groups)} saved -> {ckpt}", flush=True)


def main():
    gtX, genes, groups = load_gt()
    if CT_MODE == "all":
        days = sorted(set(d for _, d in groups))
        groups = [("all", d) for d in days]
        print(f"[allct] stage-only generation: {len(groups)} stages, cell_type='all'")
    mg = int(os.environ.get("MAX_GROUPS", "0"))
    if mg:
        groups = groups[:mg]; print(f"[smoke] limited to {mg} groups")
    vocab_list = genes  # 1925 devo panel
    slope, intercept = get_slope_intercept(vocab_list)
    mp = BASE if MODEL == "zeroshot" else ft_model_path()
    print(f"[{SPECIES}/{MODEL}] GT groups={len(groups)} genes={len(genes)} | slope={slope:.4f} int={intercept:.4f} | model={mp}")
    generate(mp, groups, vocab_list, slope, intercept)
    print(f"[{SPECIES}/{MODEL}] generation done")


if __name__ == "__main__":
    main()
