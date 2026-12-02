"""Redes para pronóstico directo multi-horizonte (H = 30 salidas a la vez).

Ambas redes terminan en la misma cabeza de salida, que para cada día h produce:
  μ_h   = s · exp(o_h)                 media (conteo esperado); s = media de entrenamiento de la ruta
  q_h   = μ_h + s · softplus(d_h)      cuantil alto (P90); por construcción q_h >= μ_h (sin cruces)
  α_h   = softplus(a_h) + 1e-4         dispersión (solo si la pérdida es binomial negativa)

MLPNet : [rezagos (L) | calendario de los H días objetivo (H·k) | embedding de la ruta] -> capas densas.
SeqNet : codificador LSTM / GRU / CNN-1D sobre la secuencia de L días [y_t/s, calendario_t]; su estado
         final se concatena con el calendario futuro y el embedding y pasa por una cabeza densa.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _act(nombre: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[nombre]()


def _mlp(d_in: int, capas: list[int], act: str, dropout: float) -> tuple[nn.Sequential, int]:
    mods, d = [], d_in
    for u in capas:
        mods += [nn.Linear(d, u), _act(act), nn.Dropout(dropout)]
        d = u
    return nn.Sequential(*mods), d


class Salida(nn.Module):
    def __init__(self, d_in: int, H: int, negbin: bool):
        super().__init__()
        self.H, self.negbin = H, negbin
        self.n_out = 3 if negbin else 2
        self.lin = nn.Linear(d_in, H * self.n_out)

    def forward(self, z: torch.Tensor, s: torch.Tensor):
        o = self.lin(z).view(-1, self.n_out, self.H)
        mu = s[:, None] * torch.exp(o[:, 0].clamp(-10.0, 10.0))
        q = mu + s[:, None] * F.softplus(o[:, 1])
        alpha = F.softplus(o[:, 2]) + 1e-4 if self.negbin else None
        return mu, q, alpha


class _Base(nn.Module):
    def __init__(self, R: int, emb: int):
        super().__init__()
        self.emb = nn.Embedding(R, emb) if (R > 1 and emb > 0) else None
        self.d_emb = emb if self.emb is not None else 0

    def _e(self, r: torch.Tensor):
        return [self.emb(r)] if self.emb is not None else []


class MLPNet(_Base):
    def __init__(self, L: int, k: int, H: int, R: int, cfg: dict, negbin: bool):
        super().__init__(R, cfg["modelo"]["embedding_ruta"])
        m = cfg["modelo"]["mlp"]
        self.cuerpo, d = _mlp(L + H * k + self.d_emb, list(m["capas"]), m["activacion"], float(m["dropout"]))
        self.salida = Salida(d, H, negbin)

    def forward(self, hist, hist_cal, fut_cal, r, s):
        x = torch.cat([hist, fut_cal.flatten(1)] + self._e(r), dim=1)
        return self.salida(self.cuerpo(x), s)


class SeqNet(_Base):
    def __init__(self, L: int, k: int, H: int, R: int, cfg: dict, negbin: bool):
        super().__init__(R, cfg["modelo"]["embedding_ruta"])
        m = cfg["modelo"]["seq"]
        self.tipo = m["tipo"]
        drop = float(m["dropout"])
        d_in = 1 + k
        if self.tipo in ("lstm", "gru"):
            rnn = nn.LSTM if self.tipo == "lstm" else nn.GRU
            capas = int(m["capas"])
            self.enc = rnn(d_in, int(m["unidades"]), num_layers=capas, batch_first=True,
                           dropout=drop if capas > 1 else 0.0)
            d_enc = int(m["unidades"])
        elif self.tipo == "cnn":
            mods, c = [], d_in
            for ch in m["canales"]:
                mods += [nn.Conv1d(c, int(ch), int(m["kernel"]), padding=int(m["kernel"]) // 2), nn.ReLU(),
                         nn.Dropout(drop)]
                c = int(ch)
            self.enc = nn.Sequential(*mods)
            d_enc = 2 * c                       # promedio temporal + último paso
        else:
            raise ValueError(f"modelo.seq.tipo desconocido: {self.tipo}")
        self.cabeza, d = _mlp(d_enc + H * k + self.d_emb, list(m["cabeza"]), "relu", drop)
        self.salida = Salida(d, H, negbin)

    def codificar(self, hist, hist_cal):
        x = torch.cat([hist.unsqueeze(-1), hist_cal], dim=-1)        # (B, L, 1+k)
        if self.tipo == "cnn":
            h = self.enc(x.transpose(1, 2))                           # (B, C, L)
            return torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1)
        out, _ = self.enc(x)                                          # (B, L, U)
        return out[:, -1, :]

    def forward(self, hist, hist_cal, fut_cal, r, s):
        z = torch.cat([self.codificar(hist, hist_cal), fut_cal.flatten(1)] + self._e(r), dim=1)
        return self.salida(self.cabeza(z), s)


def construir_red(familia: str, L: int, k: int, H: int, R: int, cfg: dict) -> nn.Module:
    negbin = cfg["perdida"]["puntual"] == "negbin"
    if familia == "mlp":
        return MLPNet(L, k, H, R, cfg, negbin)
    if familia == "seq":
        return SeqNet(L, k, H, R, cfg, negbin)
    raise ValueError(familia)


def n_parametros(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ------------------------------------------------------------------ pérdidas
def nll_poisson(mu, y):
    """-log p(y | μ) menos su mínimo (alcanzado en μ = y): la mitad de la devianza de Poisson,
    y·log(y/μ) - (y - μ) >= 0. Tiene el mismo gradiente que la NLL; solo cambia una constante,
    así que las curvas de aprendizaje quedan en valores positivos y 0 = ajuste perfecto."""
    return torch.xlogy(y, y) - torch.xlogy(y, mu + 1e-8) - (y - mu)


def nll_negbin(mu, y, alpha):
    """Binomial negativa NB2: Var = μ + α μ². r = 1/α."""
    r = 1.0 / alpha
    return -(torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
             + r * torch.log(r / (r + mu) + 1e-12) + y * torch.log(mu / (r + mu) + 1e-12))


def pinball(y, q, tau: float):
    d = y - q
    return torch.maximum(tau * d, (tau - 1) * d)


def perdida(mu, q, alpha, y, m, s, cfg: dict) -> torch.Tensor:
    """Pérdida puntual + peso · pinball, promediada sobre días válidos. Poisson, MSE y pinball se
    dividen por la escala de la ruta para que las rutas grandes no dominen el gradiente."""
    tipo, tau, w = cfg["perdida"]["puntual"], float(cfg["perdida"]["cuantil"]), float(cfg["perdida"]["peso_cuantil"])
    sc = s[:, None]
    if tipo == "poisson":
        lp = nll_poisson(mu, y) / sc
    elif tipo == "negbin":
        lp = nll_negbin(mu, y, alpha)
    elif tipo == "mse":
        lp = ((mu - y) / sc) ** 2
    else:
        raise ValueError(tipo)
    total = lp + w * pinball(y, q, tau) / sc
    return (total * m).sum() / m.sum().clamp(min=1.0)
