"""VAE architecture shared by the CellFlow-vae training script and the inference scripts (helper module).

Factored out so inference rebuilds the SAME module the trained params belong to. Keeping a
second copy of the layer definitions in the inference script would silently produce a
shape-mismatched or differently-named parameter tree the moment either side is edited.
"""
import jax, jax.numpy as jnp, flax.linen as nn

GENES = 1925


class VAE(nn.Module):
    latent: int
    out: int

    def setup(self):
        self.e1 = nn.Dense(512); self.e2 = nn.Dense(256)
        self.mu = nn.Dense(self.latent); self.lv = nn.Dense(self.latent)
        self.d1 = nn.Dense(256); self.d2 = nn.Dense(512); self.do = nn.Dense(self.out)

    def encode(self, x):
        h = nn.relu(self.e1(x)); h = nn.relu(self.e2(h)); return self.mu(h), self.lv(h)

    def decode(self, z):
        h = nn.relu(self.d1(z)); h = nn.relu(self.d2(h)); return self.do(h)

    def __call__(self, x, rng):
        mu, lv = self.encode(x)
        z = mu + jnp.exp(0.5 * lv) * jax.random.normal(rng, mu.shape)
        return self.decode(z), mu, lv


def make_model(latent, out=GENES):
    return VAE(latent=latent, out=out)
