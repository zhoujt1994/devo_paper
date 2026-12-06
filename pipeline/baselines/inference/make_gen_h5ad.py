#!/usr/bin/env python
"""Collect the generated cells into one h5ad per (species, generator), on the 1,925-gene panel (step 4 of
methods/2_11_baselines_text_generators.md). These h5ads are the predictions that the text-generator scorer reads.

Each row is one generated cell. obs = model, condition, cell_type, day, prompt (1..3).
    condition = "celltype"     prompted with (cell type, day)
    condition = "allcelltype"  prompted with the day only; cell_type is "all" (files under allct/)
day uses the names of the prompt list (E7 and E8 for E7.0 and E8.0). var_names are the gene names in upper case.
C2S cells keep the reconstructed values of gen_devo.py. InstructCell counts are converted to
log10(1 + counts / total * 10000) and mapped to the panel by upper-case symbol; a panel gene that is absent
from the InstructCell vocabulary is set to -1.
The paper's mouse files: zeroshot 22,176 cells (443 groups x 48 + 19 stages x 48), instructcell 1,386 cells
(443 x 3 + 19 x 3).

Usage: python make_gen_h5ad.py --species mouse --model zeroshot|instructcell      (ft and the other data sets: see choices)
Input   work/baselines/textgen/[allct/]regen_<species>_<model>_all_pb.pkl or IC_res_<species>_prompt_<K>.pkl,
        work/baselines/textgen/data/<species>_c2s_gt_adata.h5ad, exp_log/gene_vocab.npy of INSTRUCTCELL_REPO
Output  work/baselines/predictions/textgen/<c2s_zeroshot|c2s_ft|instructcell>/generated_<species>_<model>.h5ad
"""
import os, re, pickle, argparse, numpy as np, anndata as ad, pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
import tg_paths as TGP  # noqa: E402

HERE = str(TGP.TG)
DATA = str(TGP.TG_DATA)
IC_VOCAB = TGP.IC_VOCAB
ORGANOIDS = {"intestine", "lung", "pancreas", "brain"}
EMBRYO_RE = {1: r"^(.*) observed during embryonic development stage (.*)$",
             2: r"^(.*) present in embryo at developmental stage (.*)$",
             3: r"^(.*) in the embryonic development stage (.*)$"}
ORGANOID_RE = {1: r"^(.*) observed in (.*)$", 2: r"^(.*) present in (.*)$",
               3: r"^(.*) sampled from (.*)$"}


def nd(d):
    return {"E7.0": "E7", "E8.0": "E8"}.get(str(d), str(d))


def gt_panel(sp):
    gt = ad.read_h5ad(f"{DATA}/{sp}_c2s_gt_adata.h5ad")
    genes = [g.upper() for g in gt.var_names]
    groups = [(str(c), str(d)) for c, d in zip(gt.obs.cell_type, gt.obs.day)]
    return genes, groups


def groups_for(mode, ct_groups):
    if mode == "ct":
        return ct_groups
    return [("all", d) for d in sorted(set(d for _, d in ct_groups))]


def collect_c2s(sp, model, genes, ct_groups):
    Xs, meta = [], []
    for mode in ("ct", "allct"):
        d = HERE if mode == "ct" else f"{HERE}/allct"
        p = f"{d}/regen_{sp}_{model}_all_pb.pkl"
        if not os.path.exists(p):
            continue
        groups = groups_for(mode, ct_groups)
        cond = "celltype" if mode == "ct" else "allcelltype"
        for k, gd in pickle.load(open(p, "rb")).items():
            for gi, mat in gd.items():
                mat = np.asarray(mat, np.float32)
                ct, day = groups[gi]
                Xs.append(mat)
                meta += [(model, cond, ct, day, k)] * mat.shape[0]
    return Xs, meta


def collect_ic(sp, model, genes, ct_groups):
    PR = ORGANOID_RE if sp in ORGANOIDS else EMBRYO_RE
    voc = [str(g).upper() for g in np.load(IC_VOCAB, allow_pickle=True)]
    pos = {g: i for i, g in enumerate(genes)}
    ic2panel = [pos.get(g, -1) for g in voc]
    Xs, meta = [], []
    for mode in ("ct", "allct"):
        d = HERE if mode == "ct" else f"{HERE}/allct"
        cond = "celltype" if mode == "ct" else "allcelltype"
        for K in (1, 2, 3):
            p = f"{d}/IC_res_{sp}_prompt_{K}.pkl"
            if not os.path.exists(p):
                continue
            pat = re.compile(PR[K])
            for key, vec in pickle.load(open(p, "rb")).items():
                m = pat.match(key)
                if not m:
                    continue
                ct, day = m.group(1), nd(m.group(2))
                v = np.asarray(vec, float); s = v.sum()
                vn = np.log10(1.0 + (v / s * 1e4 if s > 0 else v))
                panel = np.full(len(genes), -1.0, np.float32)
                for j, col in enumerate(ic2panel):
                    if col >= 0:
                        panel[col] = vn[j]
                Xs.append(panel[None, :]); meta.append((model, cond, ct, day, K))
    return Xs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True,
                    choices=["mouse", "human", "intestine", "lung", "pancreas", "brain"])
    ap.add_argument("--model", required=True, choices=["zeroshot", "ft", "instructcell"])
    a = ap.parse_args()
    genes, ct_groups = gt_panel(a.species)
    if a.model == "instructcell":
        Xs, meta = collect_ic(a.species, a.model, genes, ct_groups)
    else:
        Xs, meta = collect_c2s(a.species, a.model, genes, ct_groups)
    if not Xs:
        print(f"no generations for {a.species}/{a.model}"); return
    X = np.concatenate(Xs, 0).astype(np.float32)
    obs = pd.DataFrame(meta, columns=["model", "condition", "cell_type", "day", "prompt"])
    adata = ad.AnnData(X=X, obs=obs); adata.var_names = genes
    out = TGP.gen_h5ad(a.species, a.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    print(f"wrote {out}  shape={adata.shape}")
    print("  condition x prompt counts:\n", obs.groupby(["condition", "prompt"]).size().to_string())


if __name__ == "__main__":
    main()
