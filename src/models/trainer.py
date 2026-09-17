"""Bucle de entrenamiento por pliegue (Sección 11 de la spec).

AdamW, coseno con warmup por paso, AMP solo en CUDA, recorte de gradiente,
early stopping sobre la media de Huber de validación de ambos horizontes y
checkpoint del mejor estado (modelo + parámetros de la pérdida).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import metrics_by_horizon
from src.features.targets import TargetScaler

log = logging.getLogger(__name__)

LogFn = Callable[[str, float, int], None]
INPUT_KEYS = ("x_num", "text_emb", "text_mask", "text_known")


def _device_type(device: str) -> str:
    return "cuda" if str(device).startswith("cuda") else "cpu"


def move_batch(batch: dict, device: str) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(model: nn.Module, criterion: nn.Module, loader: DataLoader, optimizer, scheduler, grad_scaler, device: str, grad_clip: float, use_amp: bool) -> dict[str, float]:
    model.train()
    criterion.train()
    sums = {"loss_total": 0.0, "huber_h1": 0.0, "huber_h65": 0.0, "gate_mean": 0.0, "gate_mean_all_positions": 0.0}
    n_batches = 0
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=_device_type(device), dtype=torch.float16, enabled=use_amp):
            out = model(*(batch[k] for k in INPUT_KEYS))
        loss, task = criterion(out["pred"].float(), batch["y"], batch["is_synthetic"])
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(criterion.parameters()), grad_clip)
        grad_scaler.step(optimizer)
        grad_scaler.update()
        scheduler.step()
        sums["loss_total"] += float(loss.item())
        sums["huber_h1"] += float(task[0].item())
        sums["huber_h65"] += float(task[1].item())
        sums["gate_mean"] += float(out["gate_mean"].item())
        sums["gate_mean_all_positions"] += float(out["gate_mean_all_positions"].item())
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in sums.items()}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str, use_amp: bool = False) -> dict[str, np.ndarray]:
    model.eval()
    preds, ys, gates, vsn_sum, n_total = [], [], [], None, 0
    gate_all_sum = 0.0
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=_device_type(device), dtype=torch.float16, enabled=use_amp):
            out = model(*(batch[k] for k in INPUT_KEYS))
        preds.append(out["pred"].float().cpu().numpy())
        ys.append(batch["y"].float().cpu().numpy())
        # `gate_sample` es la compuerta de la última posición de consulta, la que predice
        gates.append(out["gate_sample"].float().cpu().numpy())
        n_batch = len(batch["y"])
        gate_all_sum += float(out["gate_mean_all_positions"].item()) * n_batch
        batch_vsn = out["vsn_weights"].float().mean(dim=1).sum(dim=0).cpu().numpy()
        vsn_sum = batch_vsn if vsn_sum is None else vsn_sum + batch_vsn
        n_total += n_batch
    return {
        "pred": np.concatenate(preds), "y": np.concatenate(ys), "gate": np.concatenate(gates),
        "vsn": vsn_sum / max(n_total, 1),
        # Diagnóstico secundario: media sobre todas las posiciones de consulta (spec §9.3 literal)
        "gate_all_positions": gate_all_sum / max(n_total, 1),
    }


def huber_per_task(pred: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
    return F.huber_loss(torch.as_tensor(pred), torch.as_tensor(y), reduction="none", delta=delta).mean(dim=0).numpy()


def save_checkpoint(model: nn.Module, criterion: nn.Module, path: Path, epoch: int, score: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(), "epoch": int(epoch), "val_score": float(score)}, path)


def load_checkpoint(model: nn.Module, criterion: nn.Module, path: Path, device: str) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    criterion.load_state_dict(ckpt["criterion"])
    model.to(device)
    criterion.to(device)
    return {"epoch": ckpt["epoch"], "val_score": ckpt["val_score"]}


def train_one_fold(model, criterion, train_loader, val_loader, sampler, cfg_train, device: str, ckpt_path: Path, log_metric: LogFn, target_scaler: TargetScaler) -> list[dict]:
    model.to(device)
    criterion.to(device)
    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg_train.lr, weight_decay=cfg_train.weight_decay)
    steps_per_epoch = max(len(train_loader), 1)
    scheduler = make_scheduler(optimizer, cfg_train.max_epochs * steps_per_epoch, cfg_train.warmup_epochs * steps_per_epoch)
    use_amp = bool(cfg_train.amp) and _device_type(device) == "cuda"
    grad_scaler = torch.amp.GradScaler(_device_type(device), enabled=use_amp)
    delta = float(getattr(criterion, "delta", 1.0))

    best, bad, history = float("inf"), 0, []
    checkpoint_saved = False
    for epoch in range(cfg_train.max_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_stats = train_epoch(model, criterion, train_loader, optimizer, scheduler, grad_scaler, device, cfg_train.grad_clip, use_amp)
        val = predict(model, val_loader, device, use_amp)
        val_huber = huber_per_task(val["pred"], val["y"], delta)
        val_metrics = metrics_by_horizon(target_scaler.inverse(val["y"]), target_scaler.inverse(val["pred"]))
        score = float(val_huber.mean())
        record = {
            "epoch": epoch,
            **{f"train/{k}": v for k, v in train_stats.items()},
            "val/huber_h1": float(val_huber[0]), "val/huber_h65": float(val_huber[1]),
            **{f"val/{k}": v for k, v in val_metrics.items()},
            "val/score": score,
            "text_gate_mean": train_stats["gate_mean"],
            "uw_s_h1": float(criterion.log_vars[0].item()), "uw_s_h65": float(criterion.log_vars[1].item()),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        # Registrar métricas finitas y advertir sobre métricas no finitas
        non_finite_names = []
        for name, value in record.items():
            if name != "epoch":
                if np.isfinite(value):
                    log_metric(name, float(value), epoch)
                else:
                    non_finite_names.append(name)
        if non_finite_names:
            log.warning(f"Época {epoch}: métricas no finitas: {', '.join(non_finite_names)}")
        history.append(record)
        if score < best:
            best, bad = score, 0
            save_checkpoint(model, criterion, ckpt_path, epoch, score)
            checkpoint_saved = True
        else:
            bad += 1
            if bad >= cfg_train.patience:
                break
    if not checkpoint_saved:
        scores = [h["val/score"] for h in history]
        raise RuntimeError(
            f"El entrenamiento divergió: ninguna época produjo una puntuación de validación finita. "
            f"Puntuaciones por época: {scores}"
        )
    load_checkpoint(model, criterion, ckpt_path, device)
    return history
