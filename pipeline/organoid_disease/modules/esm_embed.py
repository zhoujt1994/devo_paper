"""ESM-2 protein embedding of a set of sequences (module; used by data_prep/make_tokens_v2.py).

embed_sequences(seqs, model_name) -> (dict name -> mean-pooled vector, dimension). Needs torch and transformers; the model
(facebook/esm2_t33_650M_UR50D) is loaded from the Hugging Face cache or downloaded.
"""
import numpy as np


def embed_sequences(seqs, model_name, batch_chunks=8):
    """Mean-pooled ESM-2 representation per sequence.

    ESM-2's context is 1024 tokens including <cls>/<eos>, and several of these proteins are
    far longer (KMT2C ~4,900 aa). Truncating would represent only the N-terminus, so instead
    each sequence is split into non-overlapping 1,022-residue windows, every window is
    embedded, and the residue-level representations are averaged across ALL windows -- i.e.
    a true whole-protein mean, not a mean of the first window.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[esm] loading {model_name} on {dev}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    dim = model.config.hidden_size
    W = 1022                                          # 1024 minus <cls> and <eos>

    out = {}
    for i, (name, seq) in enumerate(seqs.items(), 1):
        windows = [seq[s:s + W] for s in range(0, len(seq), W)]
        tot = np.zeros(dim, dtype=np.float64)
        n_res = 0
        for j in range(0, len(windows), batch_chunks):
            batch = windows[j:j + batch_chunks]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad():
                h = model(**enc).last_hidden_state            # [B, L, D]
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0                                    # drop <cls>
            idx = mask.sum(1) - 1                             # last real token = <eos>
            mask[torch.arange(mask.shape[0], device=dev), idx] = 0
            m = mask.unsqueeze(-1).float()
            tot += (h * m).sum((0, 1)).double().cpu().numpy()
            n_res += int(mask.sum().item())
        assert n_res == len(seq), f"{name}: pooled {n_res} residues, sequence is {len(seq)}"
        out[name] = tot / n_res
        print(f"  [{i}/{len(seqs)}] {name:<9} len={len(seq):>5} windows={len(windows)}", flush=True)
    return out, dim
