"""TimeGAN condicional con crítico Wasserstein y penalización de gradiente (Sección 10 / Fase 8, S=4 segmentos).

Componentes GRU sobre secuencias X de longitud L + H (Yoon et al., 2019):
  embedder e: X -> Z,  recovery r: Z -> X  (autoencoder al espacio latente)
  supervisor s: Z_{1..t} -> Z_{t+1}        (dinámica temporal en el latente)
  generator g: (ruido, c) -> Z,  critic D: (Z, c) -> R  (sin sigmoide)

Condición c = [medias [CLS] de los S segmentos, one-hot decil de volatilidad],
proyectada por capas propias del generador y del crítico (una proyección por segmento;
no se comparten, para que el juego adversario no mezcle gradientes).

Fases: (1) reconstrucción min ||X - r(e(X))||²; (2) supervisada
min ||e(X)_{t+1} - s(e(X)_{1..t})||²; (3) conjunta con WGAN-GP:
  crítico:   E[D(g)] - E[D(e(X))] + λ_GP E[(||∇ D(ẑ)|| - 1)²],  ẑ = ε z + (1-ε) g
  generador: -E[D(g)] + η_s L_sup + η_m (|μ_real - μ_syn| + |σ_real - σ_syn|)
La penalización de gradiente impone la condición 1-Lipschitz del crítico sin
recorte de pesos (Gulrajani et al., 2017).

Nota: la penalización requiere doble backward a través de la GRU del
crítico; cuDNN no lo soporta, por eso ese forward se ejecuta con cuDNN
desactivado.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GRUBlock(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h)


class CondProjector(nn.Module):
    def __init__(self, d_emb: int, n_vol_bins: int, d_cond_proj: int, n_segments: int = 4):
        super().__init__()
        self.d_emb = d_emb
        self.n_segments = n_segments
        self.projs = nn.ModuleList([nn.Linear(d_emb, d_cond_proj) for _ in range(n_segments)])
        self.d_out = n_segments * d_cond_proj + n_vol_bins

    def forward(self, c_raw: torch.Tensor) -> torch.Tensor:
        parts = [
            proj(c_raw[:, s * self.d_emb : (s + 1) * self.d_emb])
            for s, proj in enumerate(self.projs)
        ]
        vol = c_raw[:, self.n_segments * self.d_emb :]
        return torch.cat([*parts, vol], dim=-1)


class TimeGAN(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_emb: int = 768,
        n_vol_bins: int = 10,
        d_cond_proj: int = 64,
        d_z: int = 32,
        hidden: int = 32,
        d_noise: int = 32,
        n_segments: int = 4,
    ):
        super().__init__()
        self.n_features, self.d_z, self.d_noise, self.n_segments = n_features, d_z, d_noise, n_segments
        self.cond_g = CondProjector(d_emb, n_vol_bins, d_cond_proj, n_segments=n_segments)
        self.cond_d = CondProjector(d_emb, n_vol_bins, d_cond_proj, n_segments=n_segments)
        d_cond = self.cond_g.d_out
        self.embedder = GRUBlock(n_features, hidden, d_z)
        self.recovery = GRUBlock(d_z, hidden, n_features)
        self.supervisor = GRUBlock(d_z, hidden, d_z)
        self.generator = GRUBlock(d_noise + d_cond, hidden, d_z)
        self.critic_gru = nn.GRU(d_z + d_cond, hidden, batch_first=True)
        self.critic_fc = nn.Linear(hidden, 1)

    @staticmethod
    def _broadcast(c: torch.Tensor, seq_len: int) -> torch.Tensor:
        return c.unsqueeze(1).expand(-1, seq_len, -1)

    def critic(self, z: torch.Tensor, c_raw: torch.Tensor) -> torch.Tensor:
        c = self.cond_d(c_raw)
        h, _ = self.critic_gru(torch.cat([z, self._broadcast(c, z.size(1))], dim=-1))
        return self.critic_fc(h[:, -1]).squeeze(-1)

    def generate_latent(self, c_raw: torch.Tensor, seq_len: int) -> torch.Tensor:
        c = self.cond_g(c_raw)
        noise = torch.randn(c.size(0), seq_len, self.d_noise, device=c.device)
        e_hat = self.generator(torch.cat([noise, self._broadcast(c, seq_len)], dim=-1))
        return self.supervisor(e_hat)

    def critic_parameters(self):
        return list(self.critic_gru.parameters()) + list(self.critic_fc.parameters()) + list(self.cond_d.parameters())

    def generator_parameters(self):
        return list(self.generator.parameters()) + list(self.supervisor.parameters()) + list(self.cond_g.parameters())

    def autoencoder_parameters(self):
        return list(self.embedder.parameters()) + list(self.recovery.parameters())


@dataclass
class GanConfig:
    n_critic: int = 5
    lambda_gp: float = 10.0
    eta_supervised: float = 1.0
    eta_moment: float = 0.1
    epochs_ae: int = 20
    epochs_sup: int = 20
    epochs_joint: int = 50
    batch_size: int = 128
    lr: float = 1e-3

    @classmethod
    def from_config(cls, cfg_gan) -> "GanConfig":
        return cls(
            n_critic=cfg_gan.n_critic,
            lambda_gp=cfg_gan.lambda_gp,
            eta_supervised=cfg_gan.eta_supervised,
            eta_moment=cfg_gan.eta_moment,
            epochs_ae=cfg_gan.epochs_ae,
            epochs_sup=cfg_gan.epochs_sup,
            epochs_joint=cfg_gan.epochs_joint,
            batch_size=cfg_gan.batch_size,
            lr=cfg_gan.lr,
        )


def supervised_loss(model: TimeGAN, z: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(model.supervisor(z)[:, :-1], z[:, 1:])


def gradient_penalty(model: TimeGAN, z_real: torch.Tensor, z_fake: torch.Tensor, c_raw: torch.Tensor) -> torch.Tensor:
    eps = torch.rand(z_real.size(0), 1, 1, device=z_real.device)
    z_hat = (eps * z_real + (1.0 - eps) * z_fake).detach().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):
        d_hat = model.critic(z_hat, c_raw)
    grads = torch.autograd.grad(d_hat.sum(), z_hat, create_graph=True)[0]
    return ((grads.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()


def moment_loss(x_fake: torch.Tensor, x_real: torch.Tensor) -> torch.Tensor:
    mean_gap = (x_fake.mean(dim=(0, 1)) - x_real.mean(dim=(0, 1))).abs().mean()
    std_gap = (x_fake.std(dim=(0, 1)) - x_real.std(dim=(0, 1))).abs().mean()
    return mean_gap + std_gap


def train_timegan(model: TimeGAN, X: np.ndarray, C: np.ndarray, cfg: GanConfig, device: str, log_fn: Callable[[str, float, int], None] | None = None, seed: int = 0) -> dict[str, list[float]]:
    torch.manual_seed(seed)
    model.to(device).train()
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
    C_t = torch.as_tensor(np.asarray(C, dtype=np.float32))
    n = len(X_t)
    batch_size = min(cfg.batch_size, n)
    n_batches = max(n // batch_size, 1)

    def batches():
        perm = torch.randperm(n)
        for s in range(0, n_batches * batch_size, batch_size):
            idx = perm[s : s + batch_size]
            yield X_t[idx].to(device), C_t[idx].to(device)

    opt_ae = torch.optim.Adam(model.autoencoder_parameters(), lr=cfg.lr)
    opt_sup = torch.optim.Adam(list(model.embedder.parameters()) + list(model.supervisor.parameters()), lr=cfg.lr)
    opt_g = torch.optim.Adam(model.generator_parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(model.critic_parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    history: dict[str, list[float]] = {"recon": [], "sup": [], "critic": [], "gen": []}

    def log(name: str, value: float, step: int) -> None:
        if log_fn is not None:
            log_fn(name, value, step)

    for epoch in range(cfg.epochs_ae):  # fase 1: reconstrucción
        total = 0.0
        for x, _ in batches():
            model.zero_grad(set_to_none=True)
            loss = F.mse_loss(model.recovery(model.embedder(x)), x)
            loss.backward()
            opt_ae.step()
            total += loss.item()
        history["recon"].append(total / n_batches)
        log("gan/recon", history["recon"][-1], epoch)

    for epoch in range(cfg.epochs_sup):  # fase 2: supervisada
        total = 0.0
        for x, _ in batches():
            model.zero_grad(set_to_none=True)
            loss = supervised_loss(model, model.embedder(x))
            loss.backward()
            opt_sup.step()
            total += loss.item()
        history["sup"].append(total / n_batches)
        log("gan/sup", history["sup"][-1], epoch)

    for epoch in range(cfg.epochs_joint):  # fase 3: conjunta con WGAN-GP
        total_d, total_g = 0.0, 0.0
        for x, c in batches():
            seq_len = x.size(1)
            # El embedder no cambia durante el bucle del crítico (opt_d solo actualiza los
            # parámetros del crítico), así que z_real se calcula una vez por lote.
            with torch.no_grad():
                z_real = model.embedder(x)
            for _ in range(cfg.n_critic):
                with torch.no_grad():
                    z_fake = model.generate_latent(c, seq_len)
                model.zero_grad(set_to_none=True)
                loss_d = model.critic(z_fake, c).mean() - model.critic(z_real, c).mean() + cfg.lambda_gp * gradient_penalty(model, z_real, z_fake, c)
                loss_d.backward()
                opt_d.step()
            z_real = model.embedder(x).detach()
            model.zero_grad(set_to_none=True)
            z_fake = model.generate_latent(c, seq_len)
            x_fake = model.recovery(z_fake)
            loss_g = -model.critic(z_fake, c).mean() + cfg.eta_supervised * supervised_loss(model, z_real) + cfg.eta_moment * moment_loss(x_fake, x)
            loss_g.backward()
            opt_g.step()
            model.zero_grad(set_to_none=True)
            z = model.embedder(x)
            loss_e = F.mse_loss(model.recovery(z), x) + 0.1 * supervised_loss(model, z)
            loss_e.backward()
            opt_ae.step()
            total_d += loss_d.item()
            total_g += loss_g.item()
        history["critic"].append(total_d / n_batches)
        history["gen"].append(total_g / n_batches)
        log("gan/critic", history["critic"][-1], epoch)
        log("gan/gen", history["gen"][-1], epoch)
    return history


@torch.no_grad()
def sample_sequences(model: TimeGAN, C_raw: np.ndarray, seq_len: int, device: str, batch_size: int = 256, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    model.to(device).eval()
    C_t = torch.as_tensor(np.asarray(C_raw, dtype=np.float32))
    out = []
    for s in range(0, len(C_t), batch_size):
        c = C_t[s : s + batch_size].to(device)
        out.append(model.recovery(model.generate_latent(c, seq_len)).cpu().numpy())
    model.train()
    return np.concatenate(out, axis=0)


def vol_bin_edges(vol: np.ndarray, n_bins: int) -> np.ndarray:
    return np.nanquantile(np.asarray(vol, dtype=float), np.linspace(0.0, 1.0, n_bins + 1)[1:-1])


def vol_bins(vol: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, np.asarray(vol, dtype=float), side="right").astype(np.int64)


def build_conditions(mean_cls: np.ndarray, positions: np.ndarray, bins: np.ndarray, n_bins: int, force_bin: int | None = None) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.int64)
    cls_flat = mean_cls[positions].reshape(len(positions), -1)
    b = np.full(len(positions), force_bin, dtype=np.int64) if force_bin is not None else bins[positions]
    onehot = np.eye(n_bins, dtype=np.float32)[np.clip(b, 0, n_bins - 1)]
    return np.concatenate([cls_flat, onehot], axis=1).astype(np.float32)


def build_gan_sequences(x_scaled: np.ndarray, positions: np.ndarray, lookback: int, horizon: int) -> np.ndarray:
    """Para cada ancla t: x[t-L+1 : t+H+1], longitud L + H."""
    return np.stack([x_scaled[t - lookback + 1 : t + horizon + 1] for t in np.asarray(positions, dtype=np.int64)]).astype(np.float32)


def targets_from_sequences(seq: np.ndarray, ret_col: int, ret_mean: float, ret_std: float, lookback: int, horizon: int) -> np.ndarray:
    """y1 = ret[L], y_H = sum(ret[L : L+H]) sobre el canal de retorno desestandarizado."""
    ret = seq[:, :, ret_col] * ret_std + ret_mean
    y1 = ret[:, lookback]
    y_h = ret[:, lookback : lookback + horizon].sum(axis=1)
    return np.stack([y1, y_h], axis=1).astype(np.float32)


class _SequenceClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 16):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h[:, -1]).squeeze(-1)


def discriminative_score(real: np.ndarray, synth: np.ndarray, epochs: int = 5, device: str = "cpu", seed: int = 0) -> float:
    """Accuracy de un clasificador GRU real vs sintético en un 20 % reservado. Cerca de 0.5 es mejor."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = min(len(real), len(synth))
    X = torch.as_tensor(np.concatenate([real[:n], synth[:n]]), dtype=torch.float32)
    y = torch.as_tensor(np.concatenate([np.ones(n), np.zeros(n)]), dtype=torch.float32)
    perm = rng.permutation(2 * n)
    split = int(0.8 * 2 * n)
    train_idx, test_idx = torch.as_tensor(perm[:split]), torch.as_tensor(perm[split:])
    clf = _SequenceClassifier(X.size(-1)).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for _ in range(epochs):
        for s in range(0, len(train_idx), 64):
            idx = train_idx[s : s + 64]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(clf(X[idx].to(device)), y[idx].to(device))
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = (clf(X[test_idx].to(device)) > 0).float().cpu()
    return float((pred == y[test_idx]).float().mean())
