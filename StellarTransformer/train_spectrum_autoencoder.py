"""Train a label-free spectrum autoencoder. Run this stage before the other two.

Example: python train_spectrum_autoencoder.py --epochs 100
Quick pipeline check: add --smoke-test --epochs 1 --output runs/smoke/autoencoder
"""

import argparse
import csv
import hashlib
import json
import random
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib

# Save figures to files during training, including runs without a display.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


# Configuration shared by all three stages. Prepared spectra need no rescaling.
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'Data' / 'stellar_data'
RUNS = ROOT.parent / 'transformer_runs'
TARGETS = ['Teff', 'FeH', 'logg']
UNITS = ['K', 'dex', 'dex']
SEED = 42
BATCH_SIZE = 32
MODEL_CONFIG = {
    'input_dim': 4000,
    'patch_size': 1,
    'd_model': 128,
    'latent_dim': 128,
    'n_heads': 4,
    'n_layers': 4,
    'dim_feedforward': 512,
    'dropout': 0.1,
    'use_fixed_positioning': False,
}


# Model: scalar flux tokens -> bidirectional Transformer -> CLS -> MLP decoder.
class EncoderBlock(nn.Module):
    """Pre-norm Transformer block using memory-efficient attention when available."""

    def __init__(self, d_model, n_heads, dim_feedforward, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        # Normalize tokens before attention; one projection creates queries,
        # keys, and values for all heads without three separate linear calls.
        self.norm_attention = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attention_output = nn.Linear(d_model, d_model)

        # The feed-forward network transforms each token independently after
        # attention has exchanged information between wavelength positions.
        self.norm_feedforward = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        # Split each token's embedding across heads: (B, heads, tokens, head_dim).
        batch_size, n_tokens, d_model = tokens.shape
        qkv = self.qkv(self.norm_attention(tokens))
        qkv = qkv.reshape(batch_size, n_tokens, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Every wavelength can attend to every other wavelength and CLS.
        # PyTorch selects a supported attention backend; evaluation disables dropout.
        attended = F.scaled_dot_product_attention(
            query, key, value, is_causal=False,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # Recombine heads and retain the input through residual additions.
        # These shortcuts let each block refine the existing token representation.
        attended = attended.transpose(1, 2).reshape(batch_size, n_tokens, d_model)
        tokens = tokens + self.residual_dropout(self.attention_output(attended))
        return tokens + self.residual_dropout(self.feedforward(self.norm_feedforward(tokens)))


class SpectrumEncoder(nn.Module):
    """Return one or three d_model-dimensional CLS representations per spectrum."""

    def __init__(self, config):
        super().__init__()
        if (config['d_model'] <= 0 or config['n_heads'] <= 0
                or config['d_model'] % config['n_heads'] != 0):
            raise ValueError('d_model and n_heads must be positive, and d_model % n_heads must equal 0.')
        self.latent_dim = config['d_model']
        self.input_dim = config['input_dim']
        self.patch_size = config.get('patch_size', 1)
        if (not isinstance(self.patch_size, int) or self.patch_size < 1
                or self.input_dim % self.patch_size != 0):
            raise ValueError('patch_size must be a positive integer that divides the spectrum length '
                             f'({self.input_dim}) exactly.')
        self.num_patches = self.input_dim // self.patch_size
        self.num_cls_tokens = config.get('num_cls_tokens', 1)
        if type(self.num_cls_tokens) is not int or self.num_cls_tokens not in (1, 3):
            raise ValueError('num_cls_tokens must be 1 or 3.')
        self.sequence_length = self.num_patches + self.num_cls_tokens
        self.use_fixed_positioning = config.get('use_fixed_positioning', False)

        # Each consecutive spectral patch becomes a vector. CLS is a learned summary token;
        # positions distinguish identical fluxes at different wavelengths.
        self.flux_embedding = nn.Linear(self.patch_size, config['d_model'])
        self.cls_token = nn.Parameter(torch.empty(1, self.num_cls_tokens, config['d_model']))
        if self.use_fixed_positioning:
            # Sequence coordinates, including every CLS, are i / sequence_length.
            positions = torch.arange(self.sequence_length, dtype=torch.float32)
            self.register_buffer(
                'fixed_positions', (positions / self.sequence_length).reshape(1, -1, 1)
            )
            self.position_projection = nn.Linear(1, config['d_model'], bias=False)
        else:
            self.position_embedding = nn.Parameter(
                torch.empty(1, self.sequence_length, config['d_model'])
            )

        # Each block has its own parameters. The final normalization sets the
        # scale of the summary representation passed to downstream models.
        self.blocks = nn.ModuleList([
            EncoderBlock(config['d_model'], config['n_heads'],
                         config['dim_feedforward'], config['dropout'])
            for _ in range(config['n_layers'])
        ])
        self.output_norm = nn.LayerNorm(config['d_model'])

        # Small random values give CLS and positions a trainable starting point.
        nn.init.normal_(self.cls_token, std=0.02)
        if not self.use_fixed_positioning:
            nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, spectra):
        # A row must contain the complete, consistently ordered spectrum.
        if spectra.ndim != 2 or spectra.shape[1] != self.input_dim:
            raise ValueError(f'Expected spectra shaped (B, {self.input_dim}).')

        # Preserve spectral order; prepend CLS after projecting nonoverlapping patches.
        patches = spectra.reshape(len(spectra), self.num_patches, self.patch_size)
        tokens = self.flux_embedding(patches)
        cls = self.cls_token.expand(len(spectra), -1, -1)
        positions = (self.position_projection(self.fixed_positions)
                     if self.use_fixed_positioning else self.position_embedding)
        tokens = torch.cat((cls, tokens), dim=1) + positions

        # Retain the normalized summary tokens after shared attention.
        for block in self.blocks:
            tokens = block(tokens)
        cls_outputs = self.output_norm(tokens[:, :self.num_cls_tokens, :])
        if self.num_cls_tokens == 1:
            return cls_outputs[:, 0, :]
        return cls_outputs


class SpectrumAutoencoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = SpectrumEncoder(config)

        # Hidden activations allow nonlinear reconstruction. The output stays
        # linear because median-normalized flux is not restricted to [0, 1].
        self.decoder = nn.Sequential(
            nn.Linear(config['d_model'], 512), nn.GELU(),
            nn.Linear(512, 1024), nn.GELU(),
            nn.Linear(1024, config['input_dim']),
        )

    def forward(self, spectra):
        # The training target is the input spectrum itself; no stellar labels enter here.
        return self.decoder(self.encoder(spectra))


# Shared data and reproducibility helpers. None of these rewrite prepared data.
class SpectrumDataset(Dataset):
    """Read only requested rows from the FP32 memory-mapped array."""

    def __init__(self, spectra, row_ids):
        self.spectra = spectra
        self.row_ids = row_ids

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, index):
        # Preserve saved row IDs and copy one row into writable CPU memory.
        # Validate on access so training never needs to inspect test flux values.
        row_id = self.row_ids[index]
        row = np.array(self.spectra[row_id], dtype=np.float32, copy=True)
        if not np.isfinite(row).all():
            raise ValueError(f'Nonfinite flux in prepared spectrum at row {row_id}.')
        return torch.from_numpy(row)


def seed_everything(seed):
    # Seed initialization and sampling across libraries; CUDA kernels may still
    # differ across hardware or versions, so this is not a bitwise guarantee.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

    # Warn rather than fail if a selected CUDA kernel is not deterministic.
    torch.use_deterministic_algorithms(True, warn_only=True)


def choose_device(name):
    # Fail clearly when CUDA was requested instead of silently starting a slow CPU run.
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Install CUDA PyTorch or use --device cpu.')
    device = torch.device(name)
    description = torch.cuda.get_device_name(0) if name == 'cuda' else 'CPU (FP32)'
    print('Device:', description, flush=True)
    return device


def autocast_context(device):
    # CUDA operations may use FP16, while trainable parameters remain FP32.
    # CPU execution uses ordinary FP32 operations with no precision context.
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()


LR_ARGUMENTS = {'lr_scheduler', 'lr_factor', 'lr_patience', 'min_lr_ratio', 'lr_threshold'}


def add_lr_arguments(parser):
    parser.add_argument('--lr-scheduler', choices=['none', 'plateau'], default='none',
                        help='Optional validation-driven learning-rate scheduler (default: none).')
    parser.add_argument('--lr-factor', type=float, default=0.5,
                        help='Learning-rate multiplier on a plateau (default: 0.5).')
    parser.add_argument('--lr-patience', type=int, default=5,
                        help='Allowed non-improving epochs before reducing the rate (default: 5).')
    parser.add_argument('--min-lr-ratio', type=float, default=0.01,
                        help="Minimum fraction of each group's initial rate (default: 0.01).")
    parser.add_argument('--lr-threshold', type=float, default=0.0,
                        help='Relative improvement threshold for scheduling (default: 0).')


def validate_lr_arguments(parser, args):
    """Reject invalid active scheduler settings before loading data."""
    if args.lr_scheduler == 'none':
        return
    if not np.isfinite(args.lr_factor) or not 0 < args.lr_factor < 1:
        parser.error('--lr-factor must be finite and strictly between 0 and 1.')
    if args.lr_patience < 0:
        parser.error('--lr-patience must be nonnegative.')
    if not np.isfinite(args.min_lr_ratio) or not 0 < args.min_lr_ratio <= 1:
        parser.error('--min-lr-ratio must be finite and in (0, 1].')
    if not np.isfinite(args.lr_threshold) or args.lr_threshold < 0:
        parser.error('--lr-threshold must be finite and nonnegative.')
    initial_rates = [args.learning_rate]
    if getattr(args, 'fine_tune', False):
        initial_rates.append(args.encoder_learning_rate)
    for rate in initial_rates:
        minimum = rate * args.min_lr_ratio
        if not np.isfinite(minimum) or not 0 < minimum <= rate:
            parser.error('Resolved minimum learning rates must be finite, positive, and <= initial rates.')


def layer_run_prefix(prefix, args, n_heads=None):
    """Label explicit layer/head counts, keeping an adaptive suffix last."""
    n_layers = getattr(args, 'n_layers', None)
    if n_layers is None and n_heads is None:
        return prefix
    adaptive_suffix = '_alr' if prefix.endswith('_alr') else ''
    stem = prefix.removesuffix('_alr')
    suffixes = []
    if n_layers is not None:
        suffixes.append(f'L{n_layers}')
    if n_heads is not None:
        suffixes.append(f'AH{n_heads}')
    for suffix in suffixes:
        if suffix not in stem.split('_'):
            stem += f'_{suffix}'
    return stem + adaptive_suffix


def seed_run_prefix(prefix, seed):
    """Label an explicit seed, keeping an existing adaptive suffix last."""
    if seed is None:
        return prefix
    adaptive_suffix = '_alr' if prefix.endswith('_alr') else ''
    stem = prefix.removesuffix('_alr')
    seed_suffix = f'SEED{seed}'
    if seed_suffix not in stem.split('_'):
        stem += f'_{seed_suffix}'
    return stem + adaptive_suffix


def lr_run_prefix(prefix, args):
    if getattr(args, 'lr_scheduler', 'none') == 'plateau' and not prefix.endswith('_alr'):
        return f'{prefix}_alr'
    return prefix


def learning_rates(optimizer):
    return [float(group['lr']) for group in optimizer.param_groups]


def make_lr_scheduler(optimizer, args, config, group_names, monitor):
    """Configure an optional scheduler without changing disabled-run metadata."""
    if getattr(args, 'lr_scheduler', 'none') == 'none':
        return None
    initial_rates = learning_rates(optimizer)
    minimum_rates = [rate * args.min_lr_ratio for rate in initial_rates]
    if len(group_names) != len(initial_rates):
        raise ValueError('Scheduler group names must match optimizer groups.')
    if any(not np.isfinite(rate) or rate <= 0 for rate in minimum_rates):
        raise ValueError('Minimum learning rates must be finite and positive.')
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.lr_factor, patience=args.lr_patience,
        threshold=args.lr_threshold, threshold_mode='rel', cooldown=0, min_lr=minimum_rates,
    )
    config.update({
        'adaptive_lr': True, 'lr_scheduler': 'ReduceLROnPlateau',
        'lr_factor': args.lr_factor, 'lr_patience': args.lr_patience,
        'lr_threshold': args.lr_threshold, 'lr_threshold_mode': 'rel', 'lr_cooldown': 0,
        'min_lr_ratio': args.min_lr_ratio, 'lr_monitor': monitor,
        'lr_group_names': list(group_names), 'initial_learning_rates': initial_rates,
        'minimum_learning_rates': minimum_rates,
    })
    if len(initial_rates) == 1:
        config.update({'min_lr': minimum_rates[0], 'initial_learning_rate': initial_rates[0]})
    return scheduler


def record_best_learning_rates(config, epoch_rates):
    """Snapshot rates used by the selected weights before the next scheduler step."""
    config['best_epoch_learning_rates'] = epoch_rates.copy()
    config['last_epoch_learning_rates'] = epoch_rates.copy()
    config['final_learning_rates'] = epoch_rates.copy()
    if len(epoch_rates) == 1:
        config['final_learning_rate'] = epoch_rates[0]


def step_lr_scheduler(scheduler, validation_loss, epoch_rates, config, row, writer,
                      epoch, log_current=True):
    """Step after checkpoint selection and log used versus next-epoch rates."""
    if not np.isfinite(validation_loss):
        raise ValueError('Scheduler requires finite validation loss.')
    scheduler.step(validation_loss)
    next_rates = learning_rates(scheduler.optimizer)
    config['last_epoch_learning_rates'] = epoch_rates.copy()
    config['final_learning_rates'] = next_rates.copy()
    single_group = len(epoch_rates) == 1
    if single_group:
        config['final_learning_rate'] = next_rates[0]
    for name, used, next_rate in zip(config['lr_group_names'], epoch_rates, next_rates):
        key = 'learning_rate' if single_group else f'{name}_learning_rate'
        tag = 'learning_rate' if single_group else f'learning_rate/{name}'
        next_tag = 'next_learning_rate' if single_group else f'next_learning_rate/{name}'
        row.update({key: used, f'next_{key}': next_rate})
        if log_current:
            writer.add_scalar(tag, used, epoch)
        writer.add_scalar(next_tag, next_rate, epoch)
        if next_rate < used:
            label = 'learning rate' if single_group else f'{name} learning rate'
            print(f'Epoch {epoch}: {label} reduced from {used:.6g} to {next_rate:.6g} '
                  'for the next epoch.', flush=True)


def add_data_arguments(parser, include_smoke_test=True):
    # Keep data selection, encoding batch size, and sampling options consistent
    # across stages; individual file paths can override the shared data folder.
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--spectra', type=Path, help='Override X_mlp.npy path.')
    parser.add_argument('--targets', type=Path, help='Override y_mlp.npy path.')
    parser.add_argument('--splits', type=Path, help='Override mlp_splits.npz path.')
    parser.add_argument('--scalers', type=Path, help='Override mlp_scalers.npz path.')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='Spectrum encoding batch size.')
    parser.add_argument('--seed', type=int, default=SEED)
    if include_smoke_test:
        parser.add_argument('--smoke-test', action='store_true',
                            help='Use 8/4/4 saved rows; results are functional checks only.')
    else:
        parser.set_defaults(smoke_test=False)


def load_prepared_data(args, include_targets=False):
    # Resolve existing artifacts without rerunning preparation or changing the split.
    paths = {
        'spectra': args.spectra or args.data_dir / 'X_mlp.npy',
        'targets': args.targets or args.data_dir / 'y_mlp.npy',
        'splits': args.splits or args.data_dir / 'mlp_splits.npz',
        'scalers': args.scalers or args.data_dir / 'mlp_scalers.npz',
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing prepared {name}: {path}')

    # Memory mapping reads rows when requested, avoiding a full in-memory copy.
    X = np.load(paths['spectra'], mmap_mode='r', allow_pickle=False)

    # Stage 1 inspects the label file header only; it never reads label values.
    y_header = np.load(paths['targets'], mmap_mode='r', allow_pickle=False)
    if X.ndim != 2 or X.shape[1] != 4000 or X.dtype != np.float32:
        raise ValueError(f'Expected FP32 X with shape (N, 4000); got {X.shape}, {X.dtype}.')
    if y_header.shape != (len(X), 3) or y_header.dtype.kind != 'f':
        raise ValueError(f'Expected floating-point y shaped ({len(X)}, 3).')

    # Reuse the MLP partition exactly. Duplicate or missing IDs would invalidate
    # the comparison or allow the same observation into more than one subset.
    with np.load(paths['splits'], allow_pickle=False) as saved:
        print('Split NPZ keys:', saved.files)
        if not {'train', 'validation', 'test'}.issubset(saved.files):
            raise ValueError('Split NPZ needs train, validation, and test indices.')
        splits = {name: saved[name] for name in ['train', 'validation', 'test']}
    for name, ids in splits.items():
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) < 2:
            raise ValueError(f'{name} must contain at least two integer row indices.')
    combined = np.concatenate(list(splits.values()))
    if not np.array_equal(np.sort(combined), np.arange(len(X))):
        raise ValueError('Splits must cover every row exactly once, without overlap.')

    # Check saved training-only target statistics and their column order.
    # These statistics are used for supervision only in the later stages.
    with np.load(paths['scalers'], allow_pickle=False) as saved:
        print('Scaler NPZ keys:', saved.files)
        if not {'y_mean', 'y_scale', 'target_names'}.issubset(saved.files):
            raise ValueError('Scaler NPZ needs y_mean, y_scale, and target_names.')
        mean, scale = saved['y_mean'], saved['y_scale']
        if saved['target_names'].tolist() != TARGETS:
            raise ValueError(f'Target order must be {TARGETS}.')
    if mean.shape != (3,) or scale.shape != (3,):
        raise ValueError('Target mean and scale must each have shape (3,).')
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Target scaling must be finite, with strictly positive scales.')

    # Fingerprint the full partition and record spectrum file metadata so later
    # stages reject a checkpoint paired with different rows or a changed file.
    # This records metadata, not a content hash of the complete spectrum array.
    split_hash = hashlib.sha256()
    for name, ids in splits.items():
        split_hash.update(name.encode())
        split_hash.update(ids.astype('<i8').tobytes())
    stat = paths['spectra'].stat()
    provenance = {
        'spectra_path': str(paths['spectra'].resolve()),
        'spectra_shape': list(X.shape), 'spectra_dtype': str(X.dtype),
        'spectra_size': stat.st_size, 'spectra_mtime_ns': stat.st_mtime_ns,
        'split_sha256': split_hash.hexdigest(),
    }
    print(f'Prepared X: {X.shape}, {X.dtype}; y header: {y_header.shape}, {y_header.dtype}')
    print('Original split counts:', {name: len(ids) for name, ids in splits.items()})

    # Small subsets exercise the complete pipeline without presenting their
    # metrics as results from the full experiment. Original files stay untouched.
    if args.smoke_test:
        limits = {'train': 8, 'validation': 4, 'test': 4}
        splits = {name: ids[:limits[name]] for name, ids in splits.items()}
        print('SMOKE TEST: sampled rows only; metrics are not experiment results.', flush=True)

    # Labels remain unavailable to Stage 1; downstream callers explicitly opt in.
    data = {
        'X': X, 'y': y_header if include_targets else None, 'splits': splits,
        'mean': mean.astype(np.float64), 'scale': scale.astype(np.float64),
        'paths': {name: str(path.resolve()) for name, path in paths.items()},
        'provenance': provenance,
    }
    return data


def make_spectrum_loader(data, split, batch_size, device, seed, shuffle=False):
    # Only training requests shuffled batches. Other splits retain saved row order.
    # Pinned CPU memory helps CUDA transfers; zero workers avoids Windows spawning.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        SpectrumDataset(data['X'], data['splits'][split]), batch_size=batch_size,
        shuffle=shuffle, num_workers=0, pin_memory=device.type == 'cuda',
        generator=generator,
    )


def target_values(data, split):
    # Read labels only for the requested subset, keeping test labels deferred.
    # Reject bad rows rather than silently changing the fixed comparison dataset.
    values = np.asarray(data['y'][data['splits'][split]], dtype=np.float64)
    if not np.isfinite(values).all() or np.isclose(values, -9999).any():
        raise ValueError(f'Invalid stellar targets in {split}; prepared rows are not dropped.')
    return values


def prepare_output(path):
    # Reuse an empty directory; keep previous results by numbering later runs.
    requested_path = path.resolve()
    path = requested_path
    run_number = 1
    while path.is_dir() and any(path.iterdir()):
        run_number += 1
        path = requested_path.with_name(f'{requested_path.name}_{run_number}')

    # Return the actual directory so every artifact belongs to the same run.
    path.mkdir(parents=True, exist_ok=True)
    print('Output:', path, flush=True)
    return path


def save_json(path, values):
    # Strict JSON exposes unexpected NaN/Inf settings instead of writing invalid numbers.
    path.write_text(json.dumps(values, indent=2, allow_nan=False), encoding='utf-8')


def save_csv(path, rows):
    # Use the same column order for every metric/history row and preserve precision.
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path):
    # Hash in small chunks to identify an exact artifact without loading it all at once.
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_autoencoder(path, device, data, smoke_test):
    # Load onto CPU first and validate experiment identity before allocating GPU weights.
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported autoencoder checkpoint format.')
    if checkpoint['data_provenance'] != data['provenance']:
        raise ValueError('Checkpoint spectra metadata or original split indices do not match.')
    if checkpoint['run_config']['smoke_test'] != smoke_test:
        raise ValueError('Use --smoke-test consistently; smoke checkpoints are not full experiments.')
    for name, ids in data['splits'].items():
        if not np.array_equal(checkpoint['split_ids'][name].numpy(), ids):
            raise ValueError(f'Checkpoint {name} row IDs differ from the requested experiment.')

    # Rebuild from saved architecture settings, then require every weight to match.
    # eval() disables dropout; callers separately decide whether to freeze gradients.
    checkpoint['model_config'].setdefault('use_fixed_positioning', False)
    model = SpectrumAutoencoder(checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(device).eval()
    return model, checkpoint


# Shared evaluation helpers: weighted reconstruction metrics and frozen features.
def reconstruction_metrics(model, loader, device):
    # Evaluation does not build gradient graphs or update the model.
    model.eval()
    squared_error, absolute_error = 0.0, 0.0
    baseline_squared, baseline_absolute, n_values = 0.0, 0.0, 0
    with torch.inference_mode():
        for inputs in loader:
            inputs = inputs.to(device, non_blocking=True)
            with autocast_context(device):
                predicted = model(inputs)
            error = predicted.float() - inputs
            if not torch.isfinite(error).all():
                raise ValueError('Nonfinite reconstructed flux.')

            # FP64 accumulation prevents large batches from overflowing FP16 sums.
            squared_error += error.double().square().sum().item()
            absolute_error += error.double().abs().sum().item()

            # Flux 1 is a natural trivial prediction for median-normalized spectra.
            baseline_error = inputs.double() - 1.0
            baseline_squared += baseline_error.square().sum().item()
            baseline_absolute += baseline_error.abs().sum().item()
            n_values += inputs.numel()

    # Divide by the total number of flux values, so a short final batch has the
    # correct weight rather than counting as much as a full batch.
    return {
        'MSE': squared_error / n_values, 'MAE': absolute_error / n_values,
        'constant_MSE': baseline_squared / n_values,
        'constant_MAE': baseline_absolute / n_values,
    }


def extract_latents(encoder, loader, device):
    # Disable dropout and autograd, then store features as FP32 CPU arrays.
    # Non-shuffled loaders keep these rows aligned with saved IDs and targets.
    encoder.eval()
    features = []
    with torch.inference_mode():
        for inputs in loader:
            with autocast_context(device):
                latent = encoder(inputs.to(device, non_blocking=True))
            values = latent.float().cpu().numpy()
            if values.shape != (len(inputs), encoder.latent_dim) or not np.isfinite(values).all():
                raise ValueError(f'Encoder must return finite (B, {encoder.latent_dim}) features.')
            features.append(values)
    return np.concatenate(features)


def regression_rows(actual, predicted, method, split='test'):
    # Callers supply physical units. Compute each target separately so temperature
    # in K is not combined numerically with abundance and gravity in dex.
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError('Regression predictions must be finite and aligned with targets.')
    rows = []
    for j, (target, unit) in enumerate(zip(TARGETS, UNITS)):
        error = predicted[:, j] - actual[:, j]

        # R2 compares squared error with variation around this subset's target mean;
        # it is undefined when every target value in the subset is identical.
        total = np.sum((actual[:, j] - actual[:, j].mean()) ** 2)
        rows.append({
            'method': method, 'split': split, 'target': target, 'unit': unit,
            'MAE': float(np.mean(np.abs(error))),
            'RMSE': float(np.sqrt(np.mean(error ** 2))),
            'R2': float(1 - np.sum(error ** 2) / total) if total > 0 else float('nan'),
        })
    return rows


def plot_reconstructions(model, data, split, device, path):
    # Use fixed saved row IDs so the illustrated spectra can be found again.
    row_ids = data['splits'][split][:3]
    inputs = torch.from_numpy(np.array(data['X'][row_ids], dtype=np.float32))
    model.eval()
    with torch.inference_mode(), autocast_context(device):
        predicted = model(inputs.to(device)).float().cpu().numpy()

    # Overlay the input, reconstruction, and constant reference on the same bin axis.
    fig, axes = plt.subplots(len(row_ids), 1, figsize=(12, 3 * len(row_ids)),
                             squeeze=False, constrained_layout=True)
    for index, (ax, row_id) in enumerate(zip(axes[:, 0], row_ids)):
        ax.plot(inputs[index].numpy(), label='Original', lw=0.8)
        ax.plot(predicted[index], label='Reconstructed', lw=0.8, alpha=0.85)
        ax.axhline(1, color='gray', ls=':', label='Constant flux 1')
        ax.set(xlabel='Wavelength bin', ylabel='Median-normalized flux',
               title=f'{split.capitalize()} row {row_id}')
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return row_ids.tolist()


# Stage 1: train on flux only and select the best validation checkpoint.
def train_epoch(model, loader, optimizer, scaler, device, log_every=250,
                writer=None, epoch=1):
    model.train()
    loss_sum, n_rows, successful_steps = 0.0, 0, 0
    started = perf_counter()
    for batch_index, inputs in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)

        # Clear the previous batch's gradients. Reconstruct all bins under AMP,
        # but calculate the MSE from FP32 predictions to avoid FP16 overflow.
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            predicted = model(inputs)
            loss = F.mse_loss(predicted.float(), inputs)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite reconstruction loss. Check input ranges and learning rate.')

        # Scaling protects small FP16 gradients. The scaler skips an optimizer
        # update if gradients overflow and lowers the scale before the next batch.
        scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # A lowered scale identifies a skipped update; detect a completely failed epoch.
        successful_steps += int(scaler.get_scale() >= previous_scale)
        loss_sum += loss.item() * len(inputs)
        n_rows += len(inputs)

        # Report progress within long epochs; timing includes data loading,
        # transfers, forward/backward computation, and optimizer updates.
        if batch_index % log_every == 0 or batch_index == len(loader):
            elapsed = perf_counter() - started
            remaining = elapsed * (len(loader) - batch_index) / batch_index
            if writer is not None:
                global_step = (epoch - 1) * len(loader) + batch_index
                writer.add_scalar('reconstruction/batch_MSE', loss.item(), global_step)
                writer.add_scalar('reconstruction/running_train_MSE', loss_sum / n_rows,
                                  global_step)
                writer.add_scalar('progress/epoch', epoch - 1 + batch_index / len(loader),
                                  global_step)
                writer.flush()
            print(f'  Training batch {batch_index}/{len(loader)}: '
                  f'running MSE={loss_sum / n_rows:.6g}, '
                  f'elapsed={elapsed / 60:.2f} min, remaining~{remaining / 60:.2f} min', flush=True)

    if successful_steps == 0:
        raise RuntimeError('All optimizer steps were skipped due to nonfinite gradients.')
    return loss_sum / n_rows, successful_steps


def train(args):
    run_started = perf_counter()

    # 1. Establish reproducible settings and load only the prepared flux inputs.
    seed_everything(args.seed)
    device = choose_device(args.device)
    data = load_prepared_data(args)
    output = prepare_output(args.output)

    # Test data is deferred until checkpoint selection is complete.
    train_loader = make_spectrum_loader(data, 'train', args.batch_size, device, args.seed, True)
    validation_loader = make_spectrum_loader(data, 'validation', args.batch_size, device, args.seed)

    # 2. Initialize the agreed architecture and optimizer. Model weights stay
    # FP32; GradScaler is active only for CUDA mixed-precision training.
    model_config = {
        **MODEL_CONFIG, 'd_model': args.d_model, 'latent_dim': args.d_model,
        'n_heads': args.n_heads, 'n_layers': getattr(args, 'n_layers', MODEL_CONFIG['n_layers']),
        'dropout': args.dropout,
        'use_fixed_positioning': args.use_fixed_positioning,
    }
    positioning = ('fixed normalized coordinates with trainable projection'
                   if args.use_fixed_positioning else 'learned absolute embeddings')
    print('Positioning:', positioning, flush=True)
    model = SpectrumAutoencoder(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    # Save the choices needed to interpret and reproduce this particular run.
    config = {
        'model': model_config, 'seed': args.seed, 'epochs': args.epochs,
        'positioning': positioning,
        'batch_size': args.batch_size, 'learning_rate': args.learning_rate,
        'log_every': args.log_every,
        'weight_decay': args.weight_decay, 'patience': args.patience,
        'device': str(device), 'precision': 'cuda_fp16_amp' if device.type == 'cuda' else 'fp32',
        'torch_version': str(torch.__version__), 'smoke_test': args.smoke_test,
        'data_paths': data['paths'], 'data_provenance': data['provenance'],
        'split_counts': {name: len(ids) for name, ids in data['splits'].items()},
        'normalization': 'prepared per-spectrum median; no additional normalization',
        'attention': 'noncausal scaled_dot_product_attention; automatic backend selection',
        'normalization_order': 'pre-norm blocks, final CLS LayerNorm',
        'activation': 'GELU', 'decoder_dimensions': [model_config['d_model'], 512, 1024, 4000],
    }
    scheduler = make_lr_scheduler(
        optimizer, args, config, ['model'], 'validation_reconstruction_MSE',
    )
    save_json(output / 'config.json', config)
    best_loss, waiting, history = float('inf'), 0, []
    checkpoint_path = output / 'best_autoencoder.pt'
    print(f'TensorBoard: tensorboard --logdir "{RUNS}"', flush=True)
    print('TensorBoard events:', output / 'tensorboard', flush=True)

    # Time the complete fit separately from final evaluation and plotting.
    # Each loss.item() synchronizes its batch, so pending CUDA work is included.
    fit_started = perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


    # 3. Alternate training updates with gradient-free validation each epoch.
    with SummaryWriter(str(output / 'tensorboard')) as writer:
        writer.add_text('configuration', json.dumps(config, indent=2))
        for epoch in range(1, args.epochs + 1):
            if scheduler is not None:
                epoch_rates = learning_rates(optimizer)
            print(f'Starting epoch {epoch}/{args.epochs}', flush=True)
            epoch_started = perf_counter()
            train_loss, steps = train_epoch(model, train_loader, optimizer, scaler,
                                           device, args.log_every, writer=writer, epoch=epoch)
            train_seconds = perf_counter() - epoch_started
            validation_started = perf_counter()
            validation = reconstruction_metrics(model, validation_loader, device)
            validation_seconds = perf_counter() - validation_started
            validation_loss = validation['MSE']
            if scheduler is not None and not np.isfinite(validation_loss):
                raise ValueError('Scheduler requires finite validation loss.')

            # Persist history each epoch so completed progress remains inspectable
            # if the run stops; TensorBoard provides the corresponding live curves.
            history.append({
                'epoch': epoch, 'train_MSE': train_loss, 'validation_MSE': validation_loss,
                'validation_constant_MSE': validation['constant_MSE'], 'optimizer_steps': steps,
                'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
                'train_validation_seconds': train_seconds + validation_seconds,
            })
            if scheduler is None:
                save_csv(output / 'history.csv', history)
            writer.add_scalar('reconstruction/train_MSE', train_loss, epoch)
            writer.add_scalar('reconstruction/validation_MSE', validation_loss, epoch)
            writer.add_scalar('reconstruction/validation_constant_MSE', validation['constant_MSE'], epoch)
            writer.add_scalar('timing/train_seconds', train_seconds, epoch)
            writer.add_scalar('timing/validation_seconds', validation_seconds, epoch)
            print(f'Epoch {epoch:3}: train MSE={train_loss:.6g}, validation MSE={validation_loss:.6g}, '
                  f'constant MSE={validation["constant_MSE"]:.6g}, '
                  f'train={train_seconds / 60:.2f} min, '
                  f'validation={validation_seconds / 60:.2f} min', flush=True)

            # Save improvements only. state_dict includes the encoder, CLS token,
            # positional embeddings, and decoder; split IDs preserve row provenance.
            if validation_loss < best_loss:
                best_loss, waiting = validation_loss, 0
                if scheduler is not None:
                    record_best_learning_rates(config, epoch_rates)
                torch.save({
                    'format_version': 1, 'model_config': model_config,
                    'model_state': model.state_dict(), 'run_config': config,
                    'epoch': epoch, 'validation_MSE': best_loss,
                    'data_provenance': data['provenance'],
                    'split_ids': {name: torch.from_numpy(ids.copy())
                                  for name, ids in data['splits'].items()},
                }, checkpoint_path)
            else:
                waiting += 1
            if scheduler is not None:
                step_lr_scheduler(
                    scheduler, validation_loss, epoch_rates, config, history[-1], writer, epoch,
                )
                save_csv(output / 'history.csv', history)
                save_json(output / 'config.json', config)
            writer.flush()

            # Patience counts consecutive epochs without a new validation minimum.
            if waiting >= args.patience:
                print('Early stopping: validation loss has stopped improving.', flush=True)
                break

    fit_seconds = perf_counter() - fit_started

    # Reload from disk and verify both required output shapes without test data.
    if scheduler is not None:
        del scheduler, optimizer, model
    restored, checkpoint = load_autoencoder(checkpoint_path, device, data, args.smoke_test)
    example = next(iter(validation_loader)).to(device)
    with torch.inference_mode(), autocast_context(device):
        latent = restored.encoder(example)
        reconstructed = restored(example)
    if latent.shape != (len(example), model_config['d_model']) or reconstructed.shape != example.shape:
        raise RuntimeError('Reloaded checkpoint failed the architecture shape checks.')

    # 4. Report the restored model, including its trivial-baseline comparison,
    # and save example spectra and their row IDs for visual inspection.
    final_validation = reconstruction_metrics(restored, validation_loader, device)
    plot_ids = plot_reconstructions(restored, data, 'validation', device,
                                   output / 'reconstruction_examples.png')
    config['best_epoch'] = checkpoint['epoch']
    config['best_validation'] = final_validation
    config['reconstruction_plot_row_ids'] = plot_ids
    config['checkpoint_sha256'] = file_sha256(checkpoint_path)

    # 5. Evaluate the selected model on the saved test split, with no updates.
    # Reconstruction targets are still flux values; stellar labels remain unused.
    test_started = perf_counter()
    test_loader = make_spectrum_loader(data, 'test', args.batch_size, device, args.seed)
    test_metrics = reconstruction_metrics(restored, test_loader, device)
    config['test_reconstruction_plot_row_ids'] = plot_reconstructions(
        restored, data, 'test', device, output / 'test_reconstruction_examples.png',
    )
    test_seconds = perf_counter() - test_started
    reconstruction_rows = []
    for split, metrics in [('validation', final_validation), ('test', test_metrics)]:
        reconstruction_rows.append({
            'split': split, 'method': 'autoencoder',
            'MSE': metrics['MSE'], 'MAE': metrics['MAE'],
        })
        reconstruction_rows.append({
            'split': split, 'method': 'constant_flux_1',
            'MSE': metrics['constant_MSE'], 'MAE': metrics['constant_MAE'],
        })
    save_csv(output / 'reconstruction_metrics.csv', reconstruction_rows)

    # Record measured wall-clock times, not estimates from a small smoke run.
    # Fit wall time includes validation, checkpoint writes, and epoch logging;
    # training-only time sums just the training phase of each completed epoch.
    config['test_reconstruction'] = test_metrics
    config['verified_latent_shape'] = list(latent.shape)
    config['timing'] = {
        'epochs_completed': len(history),
        'train_seconds': sum(row['train_seconds'] for row in history),
        'validation_seconds': sum(row['validation_seconds'] for row in history),
        'fit_wall_seconds': fit_seconds,
        'final_test_and_plot_seconds': test_seconds,
        'run_wall_seconds': perf_counter() - run_started,
    }
    if device.type == 'cuda':
        config['peak_cuda_allocated_GiB'] = torch.cuda.max_memory_allocated(device) / 1024**3
        config['peak_cuda_reserved_GiB'] = torch.cuda.max_memory_reserved(device) / 1024**3

    save_json(output / 'config.json', config)
    print(f'Reloaded best epoch {checkpoint["epoch"]}: latent {tuple(latent.shape)}, '
          f'reconstruction {tuple(reconstructed.shape)}', flush=True)
    print(f'Validation MSE={final_validation["MSE"]:.6g}; '
          f'constant-spectrum MSE={final_validation["constant_MSE"]:.6g}', flush=True)
    print(f'Test MSE={test_metrics["MSE"]:.6g}, MAE={test_metrics["MAE"]:.6g}; '
          f'constant-spectrum MSE={test_metrics["constant_MSE"]:.6g}, '
          f'MAE={test_metrics["constant_MAE"]:.6g}', flush=True)
    print(f'Training-only time={config["timing"]["train_seconds"] / 60:.2f} min; '
          f'fit wall time={fit_seconds / 60:.2f} min; '
          f'full run time={config["timing"]["run_wall_seconds"] / 60:.2f} min', flush=True)


def main():
    # Expose embedding and latent width alongside training settings.
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.set_defaults(seed=None)
    add_lr_arguments(parser)
    parser.add_argument('--output', type=Path,
                        help='Output directory; default: transformer_runs/PREFIX_YYYYMMDD_HHMMSS_microseconds. '
                             'Add a numbered suffix if the directory contains results.')
    parser.add_argument('--prefix', default='tfr_aenc',
                        help='Run folder prefix (default: tfr_aenc). Ignored when --output is specified.')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--d-model', type=int, default=MODEL_CONFIG['d_model'],
                        help='Embedding and latent width; must be positive and divisible by n-heads.')
    parser.add_argument('--n-heads', type=int,
                        help='Number of attention heads; must divide d-model (default: 4); adds _AH<count> when specified.')
    parser.add_argument('--n-layers', type=int, default=argparse.SUPPRESS,
                        help='Number of Transformer layers (default: 4); adds _L<count> to the prefix when specified.')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--use-fixed-positioning', action='store_true',
                        help='Use fixed normalized coordinates with a trainable linear projection '
                             'instead of learned positional embeddings.')
    parser.add_argument('--log-every', type=int, default=250,
                        help='Report training progress every this many batches.')
    args = parser.parse_args()
    specified_seed = args.seed
    if args.seed is None:
        args.seed = SEED
    n_heads_specified = args.n_heads is not None
    if not n_heads_specified:
        args.n_heads = MODEL_CONFIG['n_heads']

    # Reject invalid settings before opening data files or creating run outputs.
    if not args.prefix or any(
            not (character.isalnum() or character in '_-') for character in args.prefix):
        parser.error('Prefix must contain only letters, numbers, underscores, or hyphens.')
    if args.d_model <= 0 or args.n_heads <= 0:
        parser.error('--d-model and --n-heads must both be positive integers.')
    if args.d_model % args.n_heads != 0:
        parser.error(f'--d-model ({args.d_model}) must be divisible by --n-heads '
                     f'({args.n_heads}): d_model % n_heads must equal 0.')
    if getattr(args, 'n_layers', MODEL_CONFIG['n_layers']) < 1:
        parser.error('--n-layers must be a positive integer.')
    if min(args.epochs, args.patience, args.batch_size, args.log_every) < 1:
        parser.error('Epochs, patience, batch size, and log frequency must be positive.')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error('Weight decay must be finite and nonnegative; dropout must be in [0, 1).')
    validate_lr_arguments(parser, args)
    args.prefix = layer_run_prefix(args.prefix, args, args.n_heads if n_heads_specified else None)
    args.prefix = seed_run_prefix(args.prefix, specified_seed)
    args.prefix = lr_run_prefix(args.prefix, args)

    # Keep functional checks short and place default smoke artifacts separately.
    if args.smoke_test:
        args.epochs = min(args.epochs, 2)
    if args.output is None:
        run_root = RUNS / 'smoke' if args.smoke_test else RUNS
        args.output = run_root / f'{args.prefix}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'

    # Reduce the encoding batch size on memory failure rather than changing the model.
    try:
        train(args)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('GPU memory exhausted. Rerun in a new output directory with '
                           'a smaller --batch-size (4 -> 2 -> 1); keep the architecture.') from error


if __name__ == '__main__':
    # Other stages import this file's helpers without starting autoencoder training.
    main()
