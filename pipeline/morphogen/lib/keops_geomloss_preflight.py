"""GPU check before a STATE run (helper script, called by the STATE launchers of step 5 of methods/4a_02_morphogen_heldout_combinations.md, step 4 of methods/4a_03_morphogen_background_transfer.md, step 4 of methods/4a_04_morphogen_cross_validation.md, step 5 of methods/4a_06_morphogen_heldout_dose.md).

It confirms that pykeops compiles and runs a reduction on the GPU and that the geomloss energy loss at the scale
of STATE (batch 128, set 512, latent 512) runs forward and backward in less than 5 s. Without pykeops, geomloss
uses a slow fallback and STATE training stalls. It prints PREFLIGHT_OK on success.

Inputs:  none (needs a GPU and the STATE environment).
Outputs: none.
"""
import time, torch
assert torch.cuda.is_available(), "CUDA not available"
dev = "cuda"
print("torch cuda:", torch.cuda.get_device_name(0), flush=True)

# 1) pykeops JIT compile a trivial reduction on GPU
import pykeops
from pykeops.torch import LazyTensor
x = torch.randn(2000, 3, device=dev)
xi = LazyTensor(x[:, None, :]); xj = LazyTensor(x[None, :, :])
t0 = time.time()
D = ((xi - xj) ** 2).sum(-1)          # forces keops kernel compile+run
out = D.Kmin(1, dim=1)
torch.cuda.synchronize()
print(f"pykeops OK ({time.time()-t0:.1f}s compile+run), out {tuple(out.shape)}", flush=True)

# 2) geomloss energy SamplesLoss at STATE's scale (batch128 x set512 x latent)
from geomloss import SamplesLoss
loss = SamplesLoss("energy")
B, N, Dl = 128, 512, 512
a = torch.randn(B, N, Dl, device=dev, requires_grad=True)
b = torch.randn(B, N, Dl, device=dev)
torch.cuda.synchronize(); t0 = time.time()
l = loss(a, b).mean(); l.backward()
torch.cuda.synchronize()
dt = time.time() - t0
print(f"geomloss energy [B{B} N{N} D{Dl}] fwd+bwd {dt:.2f}s loss {l.item():.4f}", flush=True)
assert dt < 5.0, f"energy loss still slow ({dt:.1f}s) -> keops not engaged"
print("PREFLIGHT_OK", flush=True)
