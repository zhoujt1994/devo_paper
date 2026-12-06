"""Species-balanced source-distribution sampling for CellFlow (helper module; imported by the three CellFlow
training scripts when CF_BALANCED=1, which the benchmark models of the paper use).

TrainSampler.sample() draws `source_dist_idx = rng.integers(0, n_source_dists)` -- UNIFORM over
source distributions, where one is a (species, source-stage) group keyed by the `split` covariate.
Mouse contributes 12 such groups, zebrafish 9, human 2, so the per-step species share is
52% / 39% / 9% no matter how many cells each species has.

An earlier fix split each stage group into replica `split` labels so the counts came out equal. That
works, but it shrinks every group: each draw then samples its batch from 1/k of that stage's cells,
so batches are less diverse even though the union is unchanged. Sampling the index with WEIGHTS
instead leaves every group whole and is the same one-line idea the library already expresses.

Usage (before cf.train):
    import cf_balanced_sampler as B
    B.install(species_of_split)      # dict: split label -> species
"""
import numpy as np

from cellflow.data import _dataloader as _dl
from cellflow.model import _cellflow as _cf

_ORIG = _dl.TrainSampler


def make_balanced(species_of_split):
    class BalancedTrainSampler(_ORIG):
        def __init__(self, data, batch_size=1024):
            super().__init__(data, batch_size)
            # split_covariates_mask indexes the source distributions in the same order as
            # data.split_idx_to_covariates, so the species of each index is recoverable.
            idx2cov = getattr(data, "split_idx_to_covariates", None)
            sp = []
            for i in range(self.n_source_dists):
                lab = idx2cov[i] if idx2cov is not None else None
                lab = lab[0] if isinstance(lab, (tuple, list)) else lab
                sp.append(species_of_split.get(str(lab), "unknown"))
            sp = np.asarray(sp)
            w = np.zeros(len(sp), dtype=np.float64)
            for s in np.unique(sp):
                m = sp == s
                w[m] = 1.0 / (len(np.unique(sp)) * m.sum())   # equal mass per species
            self._sp, self._p = sp, w / w.sum()
            share = {s: float(self._p[sp == s].sum()) for s in np.unique(sp)}
            print(f"[balanced-sampler] {self.n_source_dists} source dists, step share "
                  f"{ {k: round(v, 3) for k, v in share.items()} }", flush=True)

        def sample(self, rng):
            # force the FIRST integers() draw (the source-dist index) to follow self._p, and let the
            # rest of the library's sampling proceed untouched
            p, n = self._p, self.n_source_dists
            forced = int(rng.choice(n, p=p))

            class _Proxy:
                def __init__(self, r):
                    self._r, self._used = r, False

                def integers(self, low, high=None, *a, **k):
                    if not self._used and high == n and low == 0:
                        self._used = True
                        return forced
                    return self._r.integers(low, high, *a, **k)

                def __getattr__(self, k):
                    return getattr(self._r, k)

            return super().sample(_Proxy(rng))
    return BalancedTrainSampler


def install(species_of_split):
    cls = make_balanced(species_of_split)
    _dl.TrainSampler = cls
    _cf.TrainSampler = cls
    return cls


def install_weighted(group_of_split, group_weight):
    """As install(), but each GROUP gets the step share given in `group_weight` (normalised), split equally over the group's source distributions.
    Used by the organoid leave-one-study-out runs (not by the embryo benchmark): brain studies weighted by chain length and, when embryo data are
    included, 80% organoid / 20% embryo, which is the mix of the corresponding Devo data variant."""
    class WeightedTrainSampler(_ORIG):
        def __init__(self, data, batch_size=1024):
            super().__init__(data, batch_size)
            idx2cov = getattr(data, "split_idx_to_covariates", None); g = []
            for i in range(self.n_source_dists):
                lab = idx2cov[i] if idx2cov is not None else None
                lab = lab[0] if isinstance(lab, (tuple, list)) else lab
                g.append(group_of_split[str(lab)])
            g = np.asarray(g); w = np.zeros(len(g), dtype=np.float64)
            for k in np.unique(g):
                w[g == k] = float(group_weight[k]) / (g == k).sum()
            self._p = w / w.sum()
            print(f"[weighted-sampler] {self.n_source_dists} source dists, step share "
                  f"{ {k: round(float(self._p[g == k].sum()), 4) for k in np.unique(g)} }", flush=True)

        def sample(self, rng):
            p, n = self._p, self.n_source_dists; forced = int(rng.choice(n, p=p))

            class _Proxy:
                def __init__(self, r):
                    self._r, self._used = r, False

                def integers(self, low, high=None, *a, **k):
                    if not self._used and high == n and low == 0:
                        self._used = True
                        return forced
                    return self._r.integers(low, high, *a, **k)

                def __getattr__(self, k):
                    return getattr(self._r, k)

            return super().sample(_Proxy(rng))
    _dl.TrainSampler = WeightedTrainSampler; _cf.TrainSampler = WeightedTrainSampler
    return WeightedTrainSampler
