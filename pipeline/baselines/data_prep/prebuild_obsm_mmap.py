#!/usr/bin/env python
"""Write the memory-map sidecar of one obsm matrix (data preparation; step 5 of methods/2_10_baselines_state.md, called by training/run_state_train.sh).

Input    <dev.h5ad> and one or more obsm keys (X_hvg; X_se)
Output   <dev.h5ad>.cellload_mmap.<key>.f32.npy, read by the patched cell-load when STATE_MMAP=1
         (configs/cell_load_local_patch.diff).

Notes of the original script
----------------------------
Build the STATE_MMAP sidecar ONCE, in a single process, before training starts.

    python prebuild_obsm_mmap.py <dev.h5ad> <obsm_key> [<obsm_key> ...]

Without this the sidecar is built lazily inside whichever DataLoader worker touches the key
first, so up to num_workers processes each materialise the full matrix (17-18 GB) and race to
write it. The write is atomic either way, but doing it here costs one copy instead of eight.

Idempotent: an existing sidecar with the right shape/dtype is left alone. Delete the .npy to
force a rebuild -- it is a derived cache, never a source of truth.
"""
import os, sys
import h5py, numpy as np


def build(h5_path, key):
    side = f"{h5_path}.cellload_mmap.{key}.f32.npy"
    with h5py.File(h5_path, "r") as f:
        path = f"/obsm/{key}"
        if path not in f:
            sys.exit(f"obsm key '{key}' not in {h5_path}")
        shape = tuple(f[path].shape)
        n = shape[0]
        if os.path.exists(side):
            m = np.load(side, mmap_mode="r")
            if m.shape == shape and m.dtype == np.float32:
                print(f"  {key}: sidecar OK {m.shape} float32 "
                      f"({os.path.getsize(side)/2**30:.1f} GB) -- kept", flush=True)
                return side
            print(f"  {key}: sidecar shape/dtype mismatch {m.shape} -> rebuilding", flush=True)
        # chunked so the builder itself never holds two copies of an 18 GB matrix
        tmp = f"{side}.tmp{os.getpid()}"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
        step = max(1, 2_000_000_000 // (int(np.prod(shape[1:])) * 4))
        for i in range(0, n, step):
            out[i:i + step] = np.asarray(f[path][i:i + step], dtype=np.float32)
            print(f"    {key}: {min(i + step, n)}/{n}", flush=True)
        out.flush()
        del out
        os.replace(tmp, side)
    print(f"  {key}: wrote {side} ({os.path.getsize(side)/2**30:.1f} GB)", flush=True)
    return side


if __name__ == "__main__":
    h5 = sys.argv[1]
    for k in sys.argv[2:]:
        build(h5, k)
