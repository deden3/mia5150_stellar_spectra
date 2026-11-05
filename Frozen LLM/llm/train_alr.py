"""Train / evaluate the spectra LLM efficiently on a single GPU (Colab T4).

Why this is fast compared with the first notebook:
  * fp16 instead of bf16 - the T4 (Turing) has no bf16 tensor cores, so bf16
    matmuls run on a slow emulated path.
  * The whole dataset lives on the GPU as fp16 (51,421 x 4,000 x 2 B = 0.4 GB);
    batches are gathered with tensor indexing, no DataLoader / Drive I/O.
  * Large batches (64-128) instead of 2-3: 51 tokens per star is tiny for the GPU.
  * Optional truncation of the LLM to its first N layers.
  * SDPA attention, no KV cache, no device_map hooks.

Usage (Colab cell or terminal):
    python -m llm.train --data_dir /content/data --out_dir /content/drive/MyDrive/runs
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .masking import DEFAULT_SENTINEL, make_mask
from .model import SpectraLLM, add_lora, load_backbone

TARGETS = ["Teff", "FeH", "logg"]
UNITS = ["K", "dex", "dex"]


@dataclass
class Config:
    data_dir: str | Path = "/content/data"
    out_dir: str | Path = "/content/runs"
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    n_layers: int | None = None          # e.g. 14 keeps the first 14 of 28 blocks
    patch_size: int = 80                 # 4000 / 80 = 50 patch tokens
    pooling: str = "last"                # "last" (readout token) or "mean"
    mask_channel: bool = False           # append 0/1 mask bits to each patch
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    batch_size: int = 64
    eval_batch_size: int = 256
    epochs: int = 10
    lr: float = 1e-3                     # projector / readout / head
    lora_lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    lr_schedule: str = "cosine"          # "cosine" (fixed length) or "plateau" (ReduceLROnPlateau, as in the MLP)
    plateau_factor: float = 0.5          # plateau: multiply the LR by this when val MSE stalls
    plateau_patience: int = 2            # plateau: cut the LR on the (n+1)-th epoch in a row without improvement
    min_lr: float = 1e-5                 # plateau: floor for the LR
    grad_clip: float = 1.0
    patience: int = 3                    # early stopping on validation MSE
    max_train_samples: int | None = None
    train_mask_frac: float = 0.0         # >0: random-mask training spectra (augmentation)
    sentinel: float = DEFAULT_SENTINEL
    gradient_checkpointing: bool = False
    max_minutes: float | None = None     # stop cleanly before a Colab time limit
    resume: bool = True
    seed: int = 42
    run_name: str | None = None
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(data_dir: str | Path, device: torch.device, chunk: int = 4096) -> dict:
    """Load X_mlp/y_mlp/splits/scalers; X goes straight to the GPU as fp16."""
    d = Path(data_dir)
    Xm = np.load(d / "X_mlp.npy", mmap_mode="r")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    X = torch.empty(Xm.shape, dtype=dtype, device=device)
    for i in range(0, len(Xm), chunk):  # chunked copy keeps host RAM low
        X[i:i + chunk] = torch.from_numpy(np.array(Xm[i:i + chunk])).to(device, dtype)
    y = np.load(d / "y_mlp.npy").astype(np.float32)
    with np.load(d / "mlp_scalers.npz") as s:
        y_mean, y_scale = s["y_mean"].astype(np.float32), s["y_scale"].astype(np.float32)
    with np.load(d / "mlp_splits.npz") as s:
        splits = {k: s[k] for k in ("train", "validation", "test")}
    y_scaled = torch.from_numpy((y - y_mean) / y_scale).to(device)
    return dict(X=X, y=y, y_scaled=y_scaled, y_mean=y_mean, y_scale=y_scale, splits=splits)


def random_bin_mask(n_rows: int, n_bins: int, frac: float, device) -> torch.Tensor:
    return torch.rand(n_rows, n_bins, device=device) < frac


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def build_model(cfg: Config, device: torch.device, backbone_override=None) -> SpectraLLM:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    backbone = load_backbone(backbone_override or cfg.model_name, dtype, cfg.n_layers)
    model = SpectraLLM(backbone, patch_size=cfg.patch_size, mask_channel=cfg.mask_channel,
                       pooling=cfg.pooling)
    if cfg.use_lora:
        add_lora(model, r=cfg.lora_r, alpha=cfg.lora_alpha)
    if cfg.gradient_checkpointing:
        model.backbone.gradient_checkpointing_enable()
    return model.to(device)


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def regression_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    out = {}
    for j, name in enumerate(TARGETS):
        e = pred[:, j] - true[:, j]
        ss_tot = ((true[:, j] - true[:, j].mean()) ** 2).sum()
        out[name] = dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                         R2=float(1 - (e ** 2).sum() / ss_tot), bias=float(e.mean()))
    return out


@torch.inference_mode()
def predict(model: SpectraLLM, data: dict, ids: np.ndarray, batch_size: int = 256,
            mask: np.ndarray | None = None, sentinel: float = DEFAULT_SENTINEL) -> np.ndarray:
    """Predictions in physical units. ``mask`` (len(ids), 4000), True = masked."""
    model.eval()
    X, dev = data["X"], data["X"].device
    out = []
    for i in range(0, len(ids), batch_size):
        idx = torch.as_tensor(ids[i:i + batch_size], device=dev)
        xb = X[idx]
        mb = None
        if mask is not None:
            mb = torch.as_tensor(mask[i:i + batch_size], device=dev)
            xb = xb.masked_fill(mb, sentinel)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(xb, mb).float().cpu())
    scaled = torch.cat(out).numpy()
    return scaled * data["y_scale"] + data["y_mean"]


def masking_sweep(model, data, ids, fracs=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), mode="random",
                  seed=2026, batch_size=256, sentinel=DEFAULT_SENTINEL) -> list[dict]:
    """MAE at each masking level and degradation = MAE_masked / MAE_unmasked."""
    true = data["y"][ids]
    rows, base = [], None
    for f in fracs:
        m = make_mask(ids, f, mode=mode, seed=seed) if f > 0 else None
        met = regression_metrics(predict(model, data, ids, batch_size, m, sentinel), true)
        base = base or met
        row = {"mask_frac": f, "mode": mode}
        for t in TARGETS:
            row[f"MAE_{t}"] = met[t]["MAE"]
            row[f"R2_{t}"] = met[t]["R2"]
            row[f"degr_{t}"] = met[t]["MAE"] / base[t]["MAE"]
        rows.append(row)
        print(f"mask {f:.0%} ({mode}): " + " | ".join(
            f"{t} MAE {row[f'MAE_{t}']:.4g} (x{row[f'degr_{t}']:.2f})" for t in TARGETS))
    return rows


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def make_optimizer(model: SpectraLLM, cfg: Config):
    lora, other = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (lora if "lora_" in n else other).append(p)
    groups = [{"params": other, "lr": cfg.lr}]
    if lora:
        groups.append({"params": lora, "lr": cfg.lora_lr})
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def cosine_lambda(total_steps: int, warmup_frac: float):
    warm = max(1, int(total_steps * warmup_frac))
    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
    return f


def train(cfg: Config, data: dict | None = None, model: SpectraLLM | None = None,
          backbone_override=None, tensorboard: bool = False) -> tuple[SpectraLLM, dict]:
    """Train the model; optionally log metrics to out_dir/run_name/tensorboard."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    run_name = cfg.run_name or time.strftime("llm_%Y%m%d_%H%M%S")
    out = Path(cfg.out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    cfg_file = out / "config.json"
    if cfg_file.exists():  # resumed/extended run: keep the original config too
        cfg_file = out / time.strftime("config_resume_%Y%m%d_%H%M%S.json")
    config = dataclasses.asdict(cfg)
    for name in ('data_dir', 'out_dir'):
        config[name] = str(config[name])
    cfg_file.write_text(json.dumps(config, indent=2))

    if data is None:
        t0 = time.time()
        data = load_data(cfg.data_dir, device)
        print(f"data on {device} in {time.time() - t0:.0f}s: X {tuple(data['X'].shape)} {data['X'].dtype}")
    if model is None:
        model = build_model(cfg, device, backbone_override)
    total, trainable = count_params(model)
    print(f"params: total {total / 1e6:.1f}M, trainable {trainable / 1e6:.2f}M")

    train_ids = data["splits"]["train"]
    if cfg.max_train_samples:
        train_ids = train_ids[:cfg.max_train_samples]
    val_ids = data["splits"]["validation"]
    steps_per_epoch = math.ceil(len(train_ids) / cfg.batch_size)

    if cfg.lr_schedule not in ("cosine", "plateau"):
        raise ValueError(f"unknown lr_schedule: {cfg.lr_schedule}")
    plateau = cfg.lr_schedule == "plateau"
    if plateau and cfg.patience <= cfg.plateau_patience + 1:
        print("warning: patience <= plateau_patience, early stopping fires before the LR is ever reduced")

    opt = make_optimizer(model, cfg)
    sched_steps = steps_per_epoch * cfg.epochs  # length of the cosine schedule / plateau warm-up base
    warm = max(1, int(sched_steps * cfg.warmup_frac))
    if plateau:
        # Linear warm-up over the first `warm` steps (set by hand in the loop), then the LR
        # only changes when validation MSE stops improving.
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=cfg.plateau_factor, patience=cfg.plateau_patience,
            threshold=0.0, min_lr=cfg.min_lr)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(sched_steps, cfg.warmup_frac))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_fn = nn.MSELoss()

    history, best, bad, start_epoch = [], float("inf"), 0, 1
    last_ckpt = out / "last.pt"
    if cfg.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["trainable"], strict=False)
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        history, best, bad, start_epoch = ck["history"], ck["best"], ck["bad"], ck["epoch"] + 1
        if ck.get("lr_schedule", "cosine") != cfg.lr_schedule:
            raise ValueError(f"{out} was trained with lr_schedule={ck.get('lr_schedule', 'cosine')!r}; "
                             "use a new run_name to switch schedules")
        if plateau:
            # No fixed length: the plateau state and the current LR (in opt) carry over as-is.
            sched.load_state_dict(ck["sched"])
            warm = ck.get("warm", warm)
            print(f"resumed from epoch {ck['epoch']} (lr {opt.param_groups[0]['lr']:.3g})")
        elif ck.get("epochs_total") == cfg.epochs:
            # Interrupted run with the same plan: continue the same LR schedule.
            sched_steps = ck["sched_steps"]
            sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(sched_steps, cfg.warmup_frac))
            sched.load_state_dict(ck["sched"])
            print(f"resumed from epoch {ck['epoch']}")
        elif cfg.epochs <= ck["epoch"]:
            print(f"run already trained to epoch {ck['epoch']}; set epochs > {ck['epoch']} to train further")
        else:
            # Extending a finished run to more epochs: the old cosine already reached ~0,
            # so start a new warm-up + cosine from cfg.lr over the remaining epochs.
            for g, lr in zip(opt.param_groups, [cfg.lr, cfg.lora_lr]):
                g["lr"] = g["initial_lr"] = lr
            sched_steps = steps_per_epoch * max(1, cfg.epochs - ck["epoch"])
            sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(sched_steps, cfg.warmup_frac))
            bad = 0
            print(f"extending run from epoch {ck['epoch']} to {cfg.epochs}: new cosine schedule from lr={cfg.lr:g}")

    X, Ys = data["X"], data["y_scaled"]
    train_ids_t = torch.as_tensor(train_ids, device=device)
    t_start = time.time()
    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(
            log_dir=str(out / 'tensorboard'),
        )
        print(f'TensorBoard logs: {out / "tensorboard"}')

    try:
        for epoch in range(start_epoch, cfg.epochs + 1):
            model.train()
            perm = train_ids_t[torch.randperm(len(train_ids_t), device=device)]
            t_ep, run_loss, n_seen = time.time(), 0.0, 0
            for step in range(steps_per_epoch):
                gstep = (epoch - 1) * steps_per_epoch + step
                if plateau and gstep < warm:
                    for g, lr in zip(opt.param_groups, [cfg.lr, cfg.lora_lr]):
                        g["lr"] = lr * (gstep + 1) / warm
                idx = perm[step * cfg.batch_size:(step + 1) * cfg.batch_size]
                xb, yb, mb = X[idx], Ys[idx], None
                if cfg.train_mask_frac > 0:
                    mb = random_bin_mask(len(idx), xb.shape[1], cfg.train_mask_frac * torch.rand(1).item(), device)
                    xb = xb.masked_fill(mb, cfg.sentinel)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    pred = model(xb, mb)
                loss = loss_fn(pred.float(), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                if not plateau:
                    sched.step()
                run_loss += loss.item() * len(idx)
                n_seen += len(idx)
                if writer is not None:
                    global_step = (epoch - 1) * steps_per_epoch + step + 1
                    writer.add_scalar('batch/train_mse', loss.item(), global_step)
                    for group_index, group in enumerate(opt.param_groups):
                        writer.add_scalar(f'lr/group_{group_index}', group['lr'], global_step)
                if step % 100 == 0:
                    rate = n_seen / (time.time() - t_ep)
                    print(f"  ep {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f} "
                          f"({rate:.0f} spectra/s, ETA epoch {(len(train_ids) - n_seen) / rate / 60:.1f} min)")
                if not math.isfinite(loss.item()):
                    raise FloatingPointError("non-finite loss: try a smaller lr or n_layers, or fp32 for this model")

            val_pred = predict(model, data, val_ids, cfg.eval_batch_size)
            val_scaled = (val_pred - data["y_mean"]) / data["y_scale"]
            val_mse = float(((val_scaled - (data["y"][val_ids] - data["y_mean"]) / data["y_scale"]) ** 2).mean())
            met = regression_metrics(val_pred, data["y"][val_ids])
            lr_now = opt.param_groups[0]["lr"]
            rec = dict(epoch=epoch, train_mse=run_loss / n_seen, val_mse=val_mse,
                       epoch_min=(time.time() - t_ep) / 60, lr=lr_now,
                       **{f"val_MAE_{t}": met[t]["MAE"] for t in TARGETS})
            history.append(rec)
            if writer is not None:
                for name, value in rec.items():
                    if name != 'epoch':
                        writer.add_scalar(f'epoch/{name}', value, epoch)
                writer.flush()
            print(f"epoch {epoch}: train MSE {rec['train_mse']:.4f} | val MSE {val_mse:.4f} | "
                  + " | ".join(f"{t} {met[t]['MAE']:.4g} {u}" for t, u in zip(TARGETS, UNITS))
                  + f" | lr {lr_now:.2g} | {rec['epoch_min']:.1f} min")
            if plateau and epoch * steps_per_epoch >= warm:
                sched.step(val_mse)
                if opt.param_groups[0]["lr"] < lr_now:
                    print(f"  val MSE stalled for {cfg.plateau_patience + 1} epochs: lr -> {opt.param_groups[0]['lr']:.2g}")

            if val_mse < best:
                best, bad = val_mse, 0
                torch.save({"trainable": model.trainable_state_dict(), "config": config,
                            "y_mean": data["y_mean"], "y_scale": data["y_scale"], "epoch": epoch},
                           out / "best.pt")
            else:
                bad += 1
            torch.save({"trainable": model.trainable_state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "history": history,
                        "best": best, "bad": bad, "epoch": epoch, "epochs_total": cfg.epochs,
                        "sched_steps": sched_steps, "lr_schedule": cfg.lr_schedule, "warm": warm}, last_ckpt)
            (out / "history.json").write_text(json.dumps(history, indent=2))
            if bad >= cfg.patience:
                print(f"early stopping at epoch {epoch}")
                break
            if cfg.max_minutes and (time.time() - t_start) / 60 > cfg.max_minutes:
                print("time budget reached; rerun with resume=True to continue")
                break
    finally:
        if writer is not None:
            writer.close()

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["trainable"], strict=False)
    print(f"restored best epoch {ck['epoch']} (val MSE {best:.4f}); outputs in {out}")
    return model, dict(history=history, out_dir=str(out), data=data)


def evaluate_test(model, data, out_dir, batch_size=256) -> dict:
    ids = data["splits"]["test"]
    pred = predict(model, data, ids, batch_size)
    met = regression_metrics(pred, data["y"][ids])
    np.savez(Path(out_dir) / "test_predictions.npz", ids=ids, y_true=data["y"][ids], y_pred=pred)
    (Path(out_dir) / "test_metrics.json").write_text(json.dumps(met, indent=2))
    for t, u in zip(TARGETS, UNITS):
        print(f"test {t}: MAE {met[t]['MAE']:.4g} {u} | RMSE {met[t]['RMSE']:.4g} | R2 {met[t]['R2']:.4f}")
    return met


def benchmark(cfg: Config, data: dict, steps: int = 15, backbone_override=None) -> float:
    """Training throughput (spectra/s) for a config - use it to pick model/layers/batch."""
    device = data["X"].device
    model = build_model(cfg, device, backbone_override)
    opt = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    ids = torch.as_tensor(data["splits"]["train"][: cfg.batch_size], device=device)
    xb, yb = data["X"][ids], data["y_scaled"][ids]
    model.train()
    for i in range(steps + 3):
        if i == 3:
            if device.type == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = nn.functional.mse_loss(model(xb).float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    rate = steps * cfg.batch_size / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    n_train = len(data["splits"]["train"])
    print(f"{cfg.model_name} layers={cfg.n_layers} lora={cfg.use_lora} bs={cfg.batch_size}: "
          f"{rate:.0f} spectra/s, ~{n_train / rate / 60:.1f} min/epoch, peak {mem:.1f} GB")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rate


def _parse() -> Config:
    p = argparse.ArgumentParser()
    for f in dataclasses.fields(Config):
        if f.name == "extra":
            continue
        default = f.default
        if isinstance(default, bool):
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            typ = {"int | None": int, "float | None": float, "str | None": str}.get(str(f.type), type(default))
            p.add_argument(f"--{f.name}", type=typ, default=default)
    return Config(**vars(p.parse_args()))


if __name__ == "__main__":
    cfg = _parse()
    model, res = train(cfg)
    evaluate_test(model, res["data"], res["out_dir"], cfg.eval_batch_size)
    sweep = masking_sweep(model, res["data"], res["data"]["splits"]["test"], sentinel=cfg.sentinel)
    (Path(res["out_dir"]) / "masking_sweep.json").write_text(json.dumps(sweep, indent=2))
