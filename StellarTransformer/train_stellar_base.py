"""Shared spectrum Transformer components, data handling and training helpers.

Training entry points import this module; it never imports a training script.
Checkpoint parameter names and numerical operations are shared unchanged.
"""

import csv
import hashlib
import json
import random
from contextlib import nullcontext
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


# Common configuration, encoder, data, scheduler and evaluation helpers.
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


# Shared Transformer encoder.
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


# Prepared spectrum datasets and reproducibility.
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


# Learning-rate scheduling and run names.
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


# Data loading, validation and provenance.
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


# Output artifacts and checkpoint fingerprints.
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


# Representation extraction and physical-unit metrics.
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


# Supervised regression heads, comparison helpers and joint training.
# Rounded reference metrics; saved MLP predictions belong to an older run.
MLP_BASELINE = {
    'Teff': {'MAE': 52.485, 'R2': 0.987},
    'FeH': {'MAE': 0.085, 'R2': 0.945},
    'logg': {'MAE': 0.126, 'R2': 0.860},
}


MLP_PREDICTION_LABEL = 'MLP saved predictions (older run)'


def make_regression_head(latent_dim=128):
    """Map encoder representations to standardized targets."""
    return nn.Sequential(
        nn.Linear(latent_dim, 64),
        nn.GELU(),
        nn.Linear(64, 32),
        nn.GELU(),
        nn.Linear(32, 3),
    )


def encoder_digest(encoder):
    # Fingerprint parameter names and values before and after head training.
    # This checks the in-memory encoder in addition to the source checkpoint file.
    digest = hashlib.sha256()
    for name, value in encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def find_mlp_run(data, requested_run):
    """Select the newest timestamped baseline, then require matching splits."""

    # Timestamped names determine recency; never fall back to an older run.
    if requested_run is None:
        candidates = sorted(run for run in (ROOT.parent / 'runs').glob('mlp_*')
                            if run.is_dir())
        if not candidates:
            raise FileNotFoundError(f'No MLP run directories in {ROOT.parent / "runs"}.')
        run = candidates[-1]
    else:
        run = requested_run

    # Inspect split IDs only; test predictions remain unopened until final evaluation.
    for name in ['split_ids.npz', 'test_predictions.npz']:
        if not (run / name).is_file():
            raise FileNotFoundError(f'Selected MLP run is missing {name}: {run}')

    digest = hashlib.sha256()
    with np.load(run / 'split_ids.npz', allow_pickle=False) as saved:
        if not {'train', 'validation', 'test'}.issubset(saved.files):
            raise ValueError(f'MLP split IDs need train, validation, and test: {run}')
        for name in ['train', 'validation', 'test']:
            digest.update(name.encode())
            digest.update(saved[name].astype('<i8').tobytes())
    if digest.hexdigest() != data['provenance']['split_sha256']:
        raise ValueError(f'Selected MLP run has different dataset splits: {run}')
    print('MLP saved predictions:', run.resolve(), flush=True)
    print('MLP comparison metrics: supplied rounded MAE/R2 reference; RMSE unavailable. '
          'Saved prediction/residual plots use the older run.', flush=True)
    return run.resolve()


def mlp_baseline_rows(run, row_ids, actual, return_predictions=False):
    """Return supplied reference metrics and optionally aligned older predictions."""

    # Compare existing predictions without retraining the MLP or changing its files.
    with np.load(run / 'test_predictions.npz', allow_pickle=False) as saved:
        required = {'row_ids', 'actual', 'predicted'}
        if not required.issubset(saved.files):
            raise ValueError(f'MLP predictions need keys {sorted(required)}.')
        saved_ids = saved['row_ids']
        if len(np.unique(saved_ids)) != len(saved_ids):
            raise ValueError('MLP prediction row IDs are duplicated.')

        # Align by original row ID so differences in saved ordering cannot
        # accidentally pair one star's prediction with another star's targets.
        positions = {int(row_id): index for index, row_id in enumerate(saved_ids)}
        if any(int(row_id) not in positions for row_id in row_ids):
            raise ValueError('MLP predictions do not cover the requested test rows.')
        indices = np.array([positions[int(row_id)] for row_id in row_ids])
        baseline_actual = saved['actual'][indices].astype(np.float64)
        predicted = saved['predicted'][indices].astype(np.float64)

    # Identical IDs are insufficient if the prepared labels have since changed.
    if not np.allclose(actual, baseline_actual, rtol=1e-7, atol=1e-6):
        raise ValueError('MLP saved test targets do not match the current prepared labels.')
    # Keep historical predictions for plotting only. Do not attribute their RMSE
    # to the improved reference, or recompute its rounded metrics on smoke subsets.
    rows = [
        {'method': 'MLP_baseline', 'split': 'test', 'target': target, 'unit': unit,
         **MLP_BASELINE[target], 'RMSE': float('nan')}
        for target, unit in zip(TARGETS, UNITS)
    ]
    return (rows, predicted) if return_predictions else rows


def log_validation_mae(writer, data, standardized_predictions, epoch):
    """Log per-target validation MAE in physical units, matching Frozen LLM tags."""
    predicted = standardized_predictions.astype(np.float64) * data['scale'] + data['mean']
    actual = target_values(data, 'validation')
    rows = regression_rows(actual, predicted, 'transformer', split='validation')
    for row in rows:
        writer.add_scalar(f'epoch/val_MAE_{row["target"]}', row['MAE'], epoch)


class RegressionSpectrumDataset(SpectrumDataset):
    """Pair each saved spectrum row with its aligned standardized targets."""

    def __init__(self, spectra, row_ids, targets):
        super().__init__(spectra, row_ids)
        if targets.shape != (len(row_ids), 3):
            raise ValueError('Targets must align with spectrum row IDs.')
        self.targets = torch.from_numpy(targets)

    def __getitem__(self, index):
        return super().__getitem__(index), self.targets[index]


def regression_spectrum_loader(data, split, batch_size, device, seed, shuffle=False):
    actual = target_values(data, split)
    targets = ((actual - data['mean']) / data['scale']).astype(np.float32)
    if not np.isfinite(targets).all():
        raise ValueError(f'Nonfinite standardized targets in {split}.')
    dataset = RegressionSpectrumDataset(data['X'], data['splits'][split], targets)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(seed),
    )


def train_finetune_epoch(encoder, head, loader, optimizer, scaler, device, max_grad_norm):
    encoder.train()
    head.train()
    parameters = list(encoder.parameters()) + list(head.parameters())
    loss_sum, n_rows, successful_steps = 0.0, 0, 0
    for spectra, targets in loader:
        spectra = spectra.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            predictions = head(encoder(spectra))
            loss = nn.functional.mse_loss(predictions.float(), targets)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite fine-tuning loss.')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=device.type != 'cuda')
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        successful_steps += int(scaler.get_scale() >= previous_scale)
        loss_sum += loss.item() * len(spectra)
        n_rows += len(spectra)
    if successful_steps == 0:
        raise RuntimeError('All fine-tuning optimizer steps were skipped.')
    return loss_sum / n_rows, successful_steps


def evaluate_finetuned(encoder, head, loader, device):
    encoder.eval()
    head.eval()
    predictions = []
    squared_error, n_values = 0.0, 0
    with torch.inference_mode():
        for spectra, targets in loader:
            with autocast_context(device):
                predicted = head(encoder(spectra.to(device, non_blocking=True)))
            values = predicted.float().cpu()
            if not torch.isfinite(values).all():
                raise ValueError('Nonfinite fine-tuned predictions.')
            squared_error += (values.double() - targets.double()).square().sum().item()
            n_values += targets.numel()
            predictions.append(values.numpy())
    return squared_error / n_values, np.concatenate(predictions)


def plot_predictions(actual, predicted, rows, path):
    # Plot each target in its physical units. Perfect predictions lie on the
    # diagonal; the displayed metrics correspond to the selected Transformer model.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for j, (ax, target, unit) in enumerate(zip(axes, TARGETS, UNITS)):
        ax.scatter(actual[:, j], predicted[:, j], s=4, alpha=0.3)
        limits = [min(actual[:, j].min(), predicted[:, j].min()),
                  max(actual[:, j].max(), predicted[:, j].max())]
        ax.plot(limits, limits, 'k--', lw=1)
        ax.set(xlabel=f'Actual {target} ({unit})', ylabel=f'Predicted {target} ({unit})',
               title=f'MAE={rows[j]["MAE"]:.3f}, R²={rows[j]["R2"]:.3f}')
    fig.savefig(path, dpi=160)
    plt.close(fig)
