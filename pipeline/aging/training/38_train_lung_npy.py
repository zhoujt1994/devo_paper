"""Training entry point of Devo spatial and Devo no spatial (step 1 of methods/5_02_aging_training_rollout_pairing_rule.md and
step 5 of methods/6_01_lung_dataset_pairs_training_prediction.md).

Trains the Devo flow-matching model (package `devo`, branch spatial_release) on a compact store: expression matrix X.npy, neighbour
index table and source -> target pair tables. Microenvironment input: the mean expression of the k nearest neighbours of the source
cell (DEVO_FM_NBR_MEAN=1), embedded by a two-layer MLP and added to the target token. Devo no spatial zeroes that embedding
(DEVO_FM_NON_SPATIAL=True). All settings come from environment variables that the launchers set (run_aging_ctonly.sh,
pipeline/lung/training/run_latent_fix.sh); the latent autoencoder is switched on by DEVO_LATENT=ae, read inside the package.

Input   $DEVO_LU_ROOT (store), $DEVO_PKG/datasets/<llm>_embeddings_*.tsv (label embeddings)
Output  $DEVO_FM_LOGGER_DIR/{model.pt, model_0.9999.pt (EMA), ckpt_<step>.pt, opt*.pt, log files}
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.environ['DEVO_PKG'], 'src'))   # src/ of the Devo package checkout (branch spatial_release): devo/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # lung_npy_dataset.py
import torch
import numpy as np
from accelerate import Accelerator
from devo.script_util import get_default_args
from devo.diffusion import create_diffusion
from devo.train_utils import TrainLoop
from devo.model import get_models
from lung_npy_dataset import get_lung_npy_dataloader
from devo.helper import logger

ROOT = os.environ['DEVO_LU_ROOT']                 # store; set by the launcher
meta = json.load(open(f'{ROOT}/meta.json'))
LOG = os.environ['DEVO_FM_LOGGER_DIR']            # run directory; set by the launcher
_K = int(np.load(f"{ROOT}/{os.environ.get('DEVO_LU_NBR_FILE','nbr_idx.npy')}", mmap_mode='r').shape[1])
_G = int(meta['gene_size'])
_LLM = meta.get('llm_model', 'GPT_LUNG')
_NON_SPATIAL = os.environ.get('DEVO_FM_NON_SPATIAL', 'False') == 'True'
_NBR_MEAN = os.environ.get('DEVO_FM_NBR_MEAN', '0') == '1'
assert _NBR_MEAN or _NON_SPATIAL, 'Devo spatial takes the neighbour mean: set DEVO_FM_NBR_MEAN=1 (or DEVO_FM_NON_SPATIAL=True)'
_SD = _G if _NBR_MEAN else _K * _G           # spatial slot width: neighbour mean (G) or k neighbours side by side (k x G)
args = get_default_args()
args.update({
    'batch_size': int(os.environ.get('DEVO_FM_BS', 256)),
    'microbatch': -1, 'log_interval': 1e2,
    'save_interval': float(os.environ.get('DEVO_FM_SAVE_INTERVAL', 1e3)),
    'lr_anneal_steps': float(os.environ.get('DEVO_FM_ANNEAL_STEPS', 4e4)),
    'weight_decay': float(os.environ.get('DEVO_FM_WD', '0.0')),
    # DEVO_FM_LR: default 1e-4. The 1500-gene loss decelerates hard after ~10k
    # steps (1.45 -> 0.70 -> 0.49), so the LR is worth sweeping.
    'lr': float(os.environ.get('DEVO_FM_LR', get_default_args()['lr'])),
    # embedding table: meta['llm_model'] (aging store: Bio-Medical-Llama-3-8B, 4096-d); lung -> GPT_LUNG
    'max_len': 2, 'tahoe': False, 'llama': 'Llama' in _LLM, 'llm_model': _LLM,
    'learn_sigma': True, 'use_embedding': False,
    'gene_size': int(meta['gene_size']),
    # spatial slot width: neighbour mean -> G ; k neighbours side by side -> k*G (k from the chosen nbr file)
    'spatial_dim': _SD,
    'hidden_sizes': int(os.environ.get('DEVO_FM_HIDDEN', 2048)),
    'num_layers': int(os.environ.get('DEVO_FM_LAYERS', 3)),
    'num_heads': int(os.environ.get('DEVO_FM_HEADS', 16)),
    # DEVO_FM_DROPOUT: encoder-layer AND token in/out dropout (unset: PyTorch's 0.1 inside the encoder only)
    'dropout': float(os.environ['DEVO_FM_DROPOUT']) if os.environ.get('DEVO_FM_DROPOUT') else None,
    'non_spatial': _NON_SPATIAL,
    # DEVO_FM_RESUME: a modelNNNNNN.pt file (optNNNNNN.pt beside it) to continue from step NNNNNN -- weights via
    # resume_model (TrainLoop's own resume path is disabled), step/optimizer/EMA set below
    'resume_model': os.environ.get('DEVO_FM_RESUME', ''), 'resume_checkpoint': LOG, 'data_dir': ROOT,
})
os.makedirs(LOG, exist_ok=True)
logger.configure(dir=LOG)
acc = Accelerator()
model = get_models(args)
diffusion = create_diffusion(timestep_respacing="", flow_matching=True,
                             fm_source_start=False)
from devo.helper.resample import create_named_schedule_sampler
sampler = create_named_schedule_sampler(args['schedule_sampler'], diffusion)
loader = get_lung_npy_dataloader(ROOT, 'train', batch_size=args['batch_size'],
                                 num_workers=int(os.environ.get('DEVO_NUM_WORKERS', 16)),
                                 llm_model=_LLM, train_mode=True)
print(f"[lung-npy] G={args['gene_size']} spatial_dim={args['spatial_dim']} "
      f"non_spatial={args['non_spatial']} "
      f"steps={args['lr_anneal_steps']:.0f}", flush=True)
tl = TrainLoop(model=model, diffusion=diffusion, data_dir=ROOT,
          batch_size=args['batch_size'], microbatch=args['microbatch'],
          lr=args['lr'], ema_rate=args['ema_rate'], log_interval=args['log_interval'],
          save_interval=args['save_interval'], resume_checkpoint=LOG,
          resume_model=args['resume_model'], use_fp16=args['use_fp16'],
          fp16_scale_growth=args['fp16_scale_growth'], schedule_sampler=sampler,
          weight_decay=args['weight_decay'], lr_anneal_steps=args['lr_anneal_steps'],
          accelerator=acc, max_len=args['max_len'], tahoe=args['tahoe'],
          mixing_ratio=None, llm_model=_LLM, dataloader=loader)
if args['resume_model']:
    import re, copy
    _rs = int(re.search(r'model(\d+)\.pt$', args['resume_model']).group(1))
    tl.resume_step = _rs                                   # LR anneal + step-tagged saves continue from here
    tl.opt.load_state_dict(torch.load(os.path.join(os.path.dirname(args['resume_model']), f'opt{_rs:06d}.pt'),
                                      map_location='cpu'))
    tl.ema_params = [copy.deepcopy(tl.mp_trainer.master_params) for _ in tl.ema_rate]   # no EMA file: restart EMA here
    print(f"[resume] weights {args['resume_model']}, optimizer opt{_rs:06d}.pt, step {_rs}", flush=True)
tl.run_loop()
