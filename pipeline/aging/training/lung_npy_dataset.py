"""Data loader of the compact store, imported by 38_train_lung_npy.py (aging and lung).

The store holds the expression matrix once (X.npy) plus index tables; one training example is gathered when it is drawn:
video = X[[i0, i1]] (source, target), spatial = [zeros, mean of X over the k neighbours of the source] (with DEVO_FM_NBR_MEAN=1).
It yields the same tuple as the loader of the Devo package, so the training loop of the package is used unchanged.
Options that the paper uses (set by the launchers): DEVO_LU_NBR_FILE (aging: nbr_idx48.npy), DEVO_FM_NBR_MEAN=1,
DEVO_LU_LABEL=celltype (aging: the label embedding of 'cell type in region' is replaced by the mean embedding of the cell type),
DEVO_LU_TGT_CT (aging: src; lung: mix with DEVO_LU_TGT_CT_P_START=0 and _END=1, the probability that the target label is replaced by
the null label rises linearly from 0 to 1 over DEVO_FM_ANNEAL_STEPS), DEVO_LU_AUG_NOISE (aging: 0.3).
The other options (validation patients, balanced sampling, patient-shift augmentation, niche mask) are left at their defaults.
"""
import os, json, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset, DataLoader


class LungNpyDataset(IterableDataset):
    def __init__(self, root, split='train', llm_model='GPT_LUNG',
                 emb_dir=None, train_mode=True):
        emb_dir = emb_dir or os.path.join(os.environ['DEVO_PKG'], 'datasets')   # label-embedding tables of the package checkout
        super().__init__()
        self.root, self.split, self.train_mode = root, split, train_mode
        self.meta = json.load(open(os.path.join(root, 'meta.json')))
        self.G = self.meta['gene_size']
        self.k = self.meta['k_nbr']          # provisional; overwritten from the nbr file
        self.stages = self.meta['stages']
        self.celltypes = self.meta['celltypes']
        # memmap: shared across workers via the OS page cache, no per-worker copy
        self.X = np.load(f'{root}/X.npy', mmap_mode='r')
        # DEVO_LU_NBR_FILE picks a different neighbour table (e.g. nbr_idx15.npy).
        # DEVO_FM_NBR_MEAN=1 collapses the k neighbours to their MEAN, so the
        # spatial slot is G wide instead of k*G -- the nbr_mean variant.
        _nf = os.environ.get('DEVO_LU_NBR_FILE', 'nbr_idx.npy')
        self.nbr = np.load(f'{root}/{_nf}', mmap_mode='r')
        self.k = self.nbr.shape[1]           # authoritative k, from the file actually loaded
        self.nbr_mean = os.environ.get('DEVO_FM_NBR_MEAN', '0') == '1'
        self.SD = self.G if self.nbr_mean else self.k * self.G
        self.i0 = np.load(f'{root}/{split}_i0.npy')
        self.i1 = np.load(f'{root}/{split}_i1.npy')
        self.s0 = np.load(f'{root}/{split}_s0.npy')
        self.s1 = np.load(f'{root}/{split}_s1.npy')
        self.c0 = np.load(f'{root}/{split}_ct0.npy')
        self.c1 = np.load(f'{root}/{split}_ct1.npy')
        _M = pd.read_parquet(f'{root}/meta.parquet')
        _pat = _M['patient'].astype(str).values if 'patient' in _M else None
        # DEVO_LU_VAL_PATIENTS=P24,P8,P18: hold these training patients out (their pairs are the validation set that
        # 132_lung_val_scoring.py scores every checkpoint on), so the stopping step and the settings are chosen
        # without the test patients
        _val = [v for v in os.environ.get('DEVO_LU_VAL_PATIENTS', '').split(',') if v]
        if _val and split == 'train':
            keep = ~np.isin(_pat[self.i0], _val)
            for a in ('i0', 'i1', 's0', 's1', 'c0', 'c1'):
                setattr(self, a, getattr(self, a)[keep])
            print(f"[lung-npy] validation patients {_val} held out: {int((~keep).sum())} pairs, {int(keep.sum())} left", flush=True)
        self.n = len(self.i0)
        # DEVO_LU_BALANCE=1: weighted sampling with replacement instead of a shuffle. Transition t gets a share
        # proportional to n_t^DEVO_LU_BAL_T_BETA (0 = equal shares, however many patients it has); within it,
        # source celltype c gets a share proportional to n_tc^DEVO_LU_BAL_CT_ALPHA (1 = as observed, 0.5 = rare types
        # lifted, AT2 from ~60% to ~25%)
        self.w = None
        if os.environ.get('DEVO_LU_BALANCE', '0') == '1':
            beta, alpha = float(os.environ.get('DEVO_LU_BAL_T_BETA', '0')), float(os.environ.get('DEVO_LU_BAL_CT_ALPHA', '0.5'))
            tk = self.s0.astype(np.int64) * 1000 + self.s1
            _, ti, tn = np.unique(tk, return_inverse=True, return_counts=True)
            _, ci, cn = np.unique(tk * 100 + self.c0, return_inverse=True, return_counts=True)
            tshare = tn.astype(float) ** beta; tshare /= tshare.sum()
            cmass = cn.astype(float) ** alpha                                    # per (t, c) group
            gt = np.zeros(len(cn), np.int64); gt[ci] = ti                         # transition of each group
            csum = np.bincount(gt, weights=cmass, minlength=len(tn))
            self.w = tshare[ti] * cmass[ci] / csum[ti] / cn[ci]
            self.w /= self.w.sum()
        # DEVO_LU_AUG_SHIFT=a: patient-shift augmentation. Each pair is moved by u * (mu[q, s0] - mu[p, s0]),
        # u ~ U(0, a), where mu[., s] is a training patient's mean expression at the source stage and q a random other
        # training patient with that stage; the same offset goes on source, target and niche, so the transition is
        # unchanged but the patient baseline is not memorisable. DEVO_LU_AUG_NOISE=s: per-spot Gaussian noise of
        # s x (gene sd) on the source and its niche only.
        self.aug_shift = float(os.environ.get('DEVO_LU_AUG_SHIFT', '0'))
        self.aug_noise = float(os.environ.get('DEVO_LU_AUG_NOISE', '0'))
        if (self.aug_shift > 0 or self.aug_noise > 0) and split == 'train':
            pc = pd.Categorical(_pat); self.pat_code = pc.codes.astype(np.int32)
            si = _M['si'].values
            self.mu, self.peers = {}, {}
            for p_ in np.unique(self.pat_code[self.i0]):
                for st_ in np.unique(self.s0[self.pat_code[self.i0] == p_]):
                    rows = np.where((self.pat_code == p_) & (si == st_))[0]
                    self.mu[(p_, st_)] = np.asarray(self.X[rows]).mean(0).astype(np.float32)
            for (p_, st_) in self.mu:
                self.peers[(p_, st_)] = [q for (q, s2) in self.mu if s2 == st_ and q != p_]
            self.gsd = np.asarray(self.X[np.sort(np.random.RandomState(0).choice(len(self.X), 20000, replace=False))]).std(0).astype(np.float32)
            print(f"[lung-npy] patient-shift aug a={self.aug_shift}, noise={self.aug_noise}: {len(self.mu)} patient x stage means", flush=True)
        else:
            self.aug_shift = self.aug_noise = 0.0

        # conditioning embeddings, gathered ONCE into lookup matrices
        def tab(field):
            d = pd.read_csv(f'{emb_dir}/{llm_model}_embeddings_{field}.tsv',
                            sep='\t', index_col=0)
            return {str(i): v for i, v in zip(d.index, d.values.astype(np.float32))}, d.shape[1]
        st, self.edim = tab('stage')
        gf, _ = tab('growth_factor')
        sp, _ = tab('species')
        di, _ = tab('disease')
        dr, _ = tab('drug')
        z = lambda: np.zeros(self.edim, np.float32)
        # vocabulary from meta.json; the defaults are the lung store's (which has none of these keys)
        self.species = self.meta.get('species', 'human')
        self.disease = self.meta.get('disease', 'lung_adenocarcinoma')
        pre = self.species
        self.E_stage = np.stack([st.get(f'{pre}_stage_{s}', z()) for s in self.stages])
        self.E_ct = np.stack([gf.get(f'{pre}_growth_factor_{c}', z()) for c in self.celltypes])
        # DEVO_LU_LABEL=celltype hides the region inside 'celltype in region' labels: every label of a celltype gets the
        # mean embedding of that celltype's labels, so the model is told the celltype only (aging spatial test, 141)
        if os.environ.get('DEVO_LU_LABEL', 'niche') == 'celltype':
            base = np.array([c.split(' in ')[0] for c in self.celltypes]); ok = np.abs(self.E_ct).sum(1) > 0
            for b_ in np.unique(base): self.E_ct[base == b_] = self.E_ct[(base == b_) & ok].mean(0)
        self.E_sp = sp.get(f'{pre}_species_{pre}', z())
        self.E_di = di.get(f'{pre}_disease_{self.disease}', z())
        self.E_dr = dr.get(f'{pre}_drug_none', z())
        # continuous time channel: meta['stage_u'] per stage (aging: rescaled age); lung has none -> 1.0
        self.U = np.asarray(self.meta.get('stage_u', [1.0] * len(self.stages)), np.float32)
        # DEVO_LU_TGT_CT=src: the target frame's celltype slot gets the SOURCE cell's label (all that
        # is known at inference). Default 'tgt' feeds the moscot-paired target cell's own label, as the
        # reported lung runs did -- that tells the model the answer's celltype when pairs cross types.
        # DEVO_LU_TGT_CT=mix: label dropout -- the target slot gets the paired target's label with probability
        # 1 - DEVO_LU_TGT_CT_P, else 'unknown' (a zero vector, the loader's null token); inference then uses
        # 'unknown' for every cell (39: DEVO_LU_TGT_CT=unknown).
        self.tgt_ct_mode = os.environ.get('DEVO_LU_TGT_CT', 'tgt')
        assert self.tgt_ct_mode in ('tgt', 'src', 'mix'), self.tgt_ct_mode
        self.tgt_ct_src = self.tgt_ct_mode == 'src'
        self.tgt_ct_p = float(os.environ.get('DEVO_LU_TGT_CT_P', '0.5'))
        # dynamic label masking: with DEVO_LU_TGT_CT_P_START/_END set, the 'unknown' probability moves linearly from
        # START to END over DEVO_FM_ANNEAL_STEPS training steps (e.g. 0 -> 1: real labels early, inference regime at
        # the end). Each dataloader worker estimates the global step from the samples it has produced
        # (samples x num_workers / batch size); workers emit whole batches in turn, so the estimate is close.
        _ps, _pe = os.environ.get('DEVO_LU_TGT_CT_P_START'), os.environ.get('DEVO_LU_TGT_CT_P_END')
        self.p_sched = (float(_ps), float(_pe)) if _ps is not None and _pe is not None else None
        self.sched_steps = float(os.environ.get('DEVO_FM_ANNEAL_STEPS', 4e4))
        self.sched_bs = int(os.environ.get('DEVO_FM_BS', 256))
        self._seen = 0
        self._nw = 1
        # DEVO_LU_NICHE: what the two spatial slots hold (the additive path embeds slot 0 onto the source token,
        # slot 1 onto the target token).  'src' (default, reported runs): [zeros, source niche].
        # 'mix' (niche mask): [source niche, TARGET cell's niche with probability 1 - DEVO_LU_NICHE_P else all -1];
        # inference then uses [source niche, all -1] (39: DEVO_LU_NICHE=mask).
        self.niche_mode = os.environ.get('DEVO_LU_NICHE', 'src')
        assert self.niche_mode in ('src', 'mix'), self.niche_mode
        assert self.niche_mode == 'src' or self.nbr_mean, 'niche mask is implemented for the neighbour-mean slot only'
        self.niche_p = float(os.environ.get('DEVO_LU_NICHE_P', '0.5'))

    def __len__(self):
        return self.n

    def _p_unknown(self):
        if self.p_sched is None:
            return self.tgt_ct_p
        frac = min(1.0, self._seen * self._nw / self.sched_bs / self.sched_steps)
        return self.p_sched[0] + (self.p_sched[1] - self.p_sched[0]) * frac

    def _one(self, j):
        a, b = int(self.i0[j]), int(self.i1[j])
        video = torch.from_numpy(np.stack([self.X[a], self.X[b]]).astype(np.float32))
        nb = np.asarray(self.nbr[a])
        if self.nbr_mean:
            blk = np.asarray(self.X[nb]).mean(0).astype(np.float32)       # (G,)
        else:
            blk = np.asarray(self.X[nb]).reshape(-1).astype(np.float32)   # (k*G,)
        if self.aug_shift > 0 or self.aug_noise > 0:
            assert self.nbr_mean, 'augmentation is implemented for the neighbour-mean slot only'
            key = (int(self.pat_code[a]), int(self.s0[j]))
            if self.aug_shift > 0 and self.peers[key]:
                q = self.peers[key][np.random.randint(len(self.peers[key]))]
                off = np.random.uniform(0, self.aug_shift) * (self.mu[(q, key[1])] - self.mu[key])
                video = video + torch.from_numpy(off)[None]
                blk = blk + off
            if self.aug_noise > 0:
                video[0] += torch.from_numpy(self.aug_noise * self.gsd * np.random.randn(self.G).astype(np.float32))
                blk = blk + self.aug_noise * self.gsd * np.random.randn(self.G).astype(np.float32)
        if self.niche_mode == 'mix':
            tgt = (np.full(self.SD, -1.0, np.float32) if torch.rand(1).item() < self.niche_p
                   else np.asarray(self.X[np.asarray(self.nbr[b])]).mean(0).astype(np.float32))
            spatial = torch.from_numpy(np.stack([blk, tgt]))
        else:
            spatial = torch.from_numpy(np.stack([np.zeros(self.SD, np.float32), blk]))
        s0, s1 = int(self.s0[j]), int(self.s1[j])
        c0, c1 = int(self.c0[j]), int(self.c1[j])
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        stage_emb = T(np.stack([self.E_stage[s0], self.E_stage[s1]]))
        if self.tgt_ct_mode == 'mix' and torch.rand(1).item() < self._p_unknown():   # torch RNG: seeded per worker
            e1 = np.zeros(self.edim, np.float32)
        else:
            e1 = self.E_ct[c0 if self.tgt_ct_src else c1]
        gf_emb = T(np.stack([self.E_ct[c0], e1]))
        sp_emb = T(np.stack([self.E_sp, self.E_sp]))
        di_emb = T(np.stack([self.E_di, self.E_di]))
        dr_emb = T(np.stack([self.E_dr, self.E_dr]))
        stage_u = torch.from_numpy(self.U[[s0, s1]].copy())
        mask = (video != -1).float()
        conc = torch.full((2,), -1.0)
        frame = torch.arange(2, dtype=torch.long)
        if self.train_mode:
            return (video, frame, stage_emb, sp_emb, gf_emb, di_emb, dr_emb,
                    stage_u, mask, spatial, conc)
        drug = np.array(['none', 'none']); gfl = np.array([self.celltypes[c0], self.celltypes[c1]])
        dis = np.array([self.disease] * 2); spc = np.array([self.species] * 2)
        stg = np.array([self.stages[s0], self.stages[s1]])
        return (video, frame, stage_emb, sp_emb, gf_emb, di_emb, dr_emb, stage_u,
                drug, gfl, dis, spc, stg, frame, gfl, mask, spatial, conc)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        idx = np.arange(self.n)
        if info is not None:                      # sharded across workers
            idx = idx[info.id::info.num_workers]
            self._nw = info.num_workers
        if self.train_mode and (self.w is not None or self.aug_shift > 0 or self.aug_noise > 0):
            np.random.seed(torch.initial_seed() % 2 ** 32)        # distinct numpy stream per worker
        while True:
            order = idx.copy()
            if self.train_mode and self.w is not None:
                pw = self.w[idx]; order = np.random.choice(idx, size=len(idx), p=pw / pw.sum())
            elif self.train_mode:
                np.random.shuffle(order)
            for j in order:
                self._seen += 1
                yield self._one(int(j))
            if not self.train_mode:
                break


def get_lung_npy_dataloader(root, split='train', batch_size=256, num_workers=16,
                            llm_model='GPT_LUNG', train_mode=True, max_len=2):
    from devo.dataset import custom_collate
    ds = LungNpyDataset(root, split=split, llm_model=llm_model, train_mode=train_mode)
    return DataLoader(ds, batch_size=batch_size,
                      collate_fn=lambda b: custom_collate(b, max_len=max_len,
                                                          train_mode=train_mode),
                      shuffle=False, num_workers=num_workers, pin_memory=True,
                      drop_last=True, persistent_workers=num_workers > 0,
                      prefetch_factor=4 if num_workers > 0 else None)
