"""Partición temporal y construcción de ventanas para pronóstico directo a 30 días.

Para un origen i (último día observado) y horizonte h = 1..H:
  entrada  = pasajeros de los días i-L+1..i (escalados por la media de entrenamiento de la ruta)
             + calendario de esos días (modelos secuenciales)
             + calendario de los días objetivo i+1..i+H (conocido con anticipación)
             + identificador de la ruta (modelo global)
  objetivo = pasajeros de los días i+1..i+H
Ninguna entrada usa información posterior al origen, salvo el calendario, que se conoce
con años de anticipación.

Partición (en días):  [ entrenamiento | validación (val_dias) | prueba (test_dias) ]
  - orígenes de entrenamiento: sus 30 días objetivo caen completos en entrenamiento
  - orígenes de validación:    objetivos completos en validación
  - orígenes de prueba:        objetivos completos en prueba, cada `paso_origen` días (origen rodante)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from calendario import matriz_calendario
from common import load_table, out_dir


@dataclass
class Datos:
    fechas: pd.DatetimeIndex            # días observados (N)
    rutas: list[str]                    # R
    Y: np.ndarray                       # (R, N) pasajeros
    M: np.ndarray                       # (R, N) 1 = dato válido (no imputado)
    C: np.ndarray                       # (N + H, k) calendario (incluye H días futuros)
    cal_nombres: list[str]
    cal: pd.DataFrame                   # calendario completo (N + H días)
    H: int
    L: int
    val_inicio: int
    test_inicio: int
    escala: np.ndarray                  # (R,) media de entrenamiento
    escala_mase: np.ndarray             # (R,) MAE del ingenuo estacional (rezago 7) en entrenamiento
    origenes: dict = field(default_factory=dict)
    origenes_descartados: dict = field(default_factory=dict)

    @property
    def R(self):
        return len(self.rutas)

    @property
    def N(self):
        return len(self.fechas)

    @property
    def k(self):
        return self.C.shape[1]


def cargar_datos(cfg: dict, L: int | None = None) -> Datos:
    od = out_dir(cfg, "datos")
    s = load_table(od / "series_diarias")
    cal = pd.read_csv(od / "calendario.csv", parse_dates=["fecha"]).set_index("fecha")
    H = int(cfg["particion"]["horizonte"])
    L = int(L or cfg["ventana"]["longitud"])

    rutas = list(dict.fromkeys(s["ruta"]))           # orden de preparar.py
    if cfg.get("_demo"):
        rutas = _rutas_demo(rutas, cfg["demo"]["n_rutas"])
    Yd = s.pivot(index="fecha", columns="ruta", values="pasajeros").sort_index()[rutas]
    Md = 1 - s.pivot(index="fecha", columns="ruta", values="imputado").sort_index()[rutas]
    fechas = pd.DatetimeIndex(Yd.index)
    ext = pd.date_range(fechas[0], fechas[-1] + pd.Timedelta(days=H), freq="D")
    faltan = ext.difference(cal.index)
    if len(faltan):
        raise ValueError(f"El calendario no cubre {len(faltan)} días; vuelvan a correr preparar.py")
    cal = cal.loc[ext]
    C, nombres = matriz_calendario(cal)

    N = len(fechas)
    pcfg = cfg["particion"]
    if pcfg.get("fecha_inicio_test"):
        test_inicio = int(fechas.get_indexer([pd.Timestamp(pcfg["fecha_inicio_test"])])[0])
        if test_inicio < 0:
            raise ValueError("fecha_inicio_test no está dentro del periodo de las series")
    else:
        test_inicio = N - int(pcfg["test_dias"])
    val_inicio = test_inicio - int(pcfg["val_dias"])
    if val_inicio < L + H + 30:
        raise ValueError(f"Muy pocos días de entrenamiento ({val_inicio}). Reduzcan test_dias/val_dias o L.")

    Y = Yd.to_numpy(dtype=np.float64).T
    M = Md.to_numpy(dtype=np.float64).T
    tr = slice(0, val_inicio)
    escala = np.array([max(1.0, np.average(Y[r, tr], weights=M[r, tr])) for r in range(len(rutas))])
    dif = np.abs(Y[:, 7:val_inicio] - Y[:, :val_inicio - 7])
    mv = M[:, 7:val_inicio] * M[:, :val_inicio - 7]
    escala_mase = np.array([max(1e-6, np.average(dif[r], weights=mv[r])) for r in range(len(rutas))])

    D = Datos(fechas, rutas, Y, M, C, nombres, cal, H, L, val_inicio, test_inicio, escala, escala_mase)
    D.origenes = {
        "train": np.arange(L - 1, val_inicio - H, int(pcfg.get("paso_origen_train", 1))),
        "val": np.arange(val_inicio - 1, test_inicio - H, int(pcfg.get("paso_origen_val", 1))),
        "test": np.arange(test_inicio - 1, N - H, int(pcfg["paso_origen"])),
        "futuro": np.array([N - 1]),
    }
    # Orígenes cuya ventana está dominada por días sin reporte (p. ej. el hueco de 2024 o
    # diciembre de 2025) se descartan.
    maxf = float(pcfg.get("max_imputado", 0.2))
    imp = (1 - M).max(axis=0)          # 1 si alguna ruta está imputada ese día
    acum = np.r_[0, np.cumsum(np.r_[imp, np.zeros(H)])]
    descartados = {}
    for k in ("train", "val", "test"):
        org = D.origenes[k]
        f_hist = (acum[org + 1] - acum[org + 1 - L]) / L
        f_fut = (acum[org + 1 + H] - acum[org + 1]) / H
        # En entrenamiento se exige entrada y salida limpias (no aprender de valores imputados);
        # en validación y prueba basta con que la salida sea evaluable (los días imputados de
        # la salida se excluyen de las métricas; la entrada imputada es lo que habría en producción).
        ok = (f_fut <= maxf) & ((f_hist <= maxf) if k == "train" else True)
        descartados[k] = int((~ok).sum())
        D.origenes[k] = org[ok]
    D.origenes_descartados = descartados
    for k in ("train", "val", "test"):
        if len(D.origenes[k]) == 0:
            raise ValueError(f"No hay orígenes de {k}: revisen val_dias/test_dias (>= horizonte {H}), "
                             f"particion.max_imputado o el periodo (datos.fecha_min / fecha_max).")
    return D


def _rutas_demo(rutas: list[str], n: int) -> list[str]:
    """En la demo usa n rutas, manteniendo juntas cada ruta y su regreso."""
    from common import ruta_inversa
    out = []
    for r in rutas:
        if len(out) >= n:
            break
        if r not in out:
            out.append(r)
            if ruta_inversa(r) in rutas and len(out) < n:
                out.append(ruta_inversa(r))
    return out


def describir_particion(D: Datos) -> dict:
    f = D.fechas
    return {
        "entrenamiento": [str(f[0].date()), str(f[D.val_inicio - 1].date())],
        "validacion": [str(f[D.val_inicio].date()), str(f[D.test_inicio - 1].date())],
        "prueba": [str(f[D.test_inicio].date()), str(f[-1].date())],
        "origenes": {k: int(len(v)) for k, v in D.origenes.items()},
        "origenes_descartados_por_imputacion": getattr(D, "origenes_descartados", {}),
        "dias_temporada_alta_prueba": int(D.cal["temporada_alta"].iloc[D.test_inicio:D.N].sum()),
    }


def lote(D: Datos, split: str, rutas_idx: list[int] | None = None, L: int | None = None) -> dict:
    """Arreglos numpy para todos los pares (ruta, origen) del split."""
    L = L or D.L
    org = D.origenes[split]
    rr = np.arange(D.R) if rutas_idx is None else np.asarray(rutas_idx)
    R_, O_ = np.meshgrid(rr, org, indexing="ij")
    r, i = R_.ravel(), O_.ravel()
    hist_idx = i[:, None] + np.arange(-L + 1, 1)[None, :]            # (B, L)
    fut_idx = i[:, None] + np.arange(1, D.H + 1)[None, :]            # (B, H)
    s = D.escala[r]
    out = {
        "r": r, "i": i, "s": s,
        "hist": (D.Y[r[:, None], hist_idx] / s[:, None]).astype(np.float32),
        "hist_cal": D.C[hist_idx].astype(np.float32),                # (B, L, k)
        "fut_cal": D.C[fut_idx].astype(np.float32),                  # (B, H, k)
    }
    if split != "futuro":
        out["y"] = D.Y[r[:, None], fut_idx].astype(np.float32)
        out["m"] = D.M[r[:, None], fut_idx].astype(np.float32)
    return out


def a_largo(D: Datos, b: dict, media: np.ndarray, p90: np.ndarray, modelo: str) -> pd.DataFrame:
    """Predicciones (B, H) -> tabla larga ruta/origen/h/fecha/y/media/p90."""
    B, H = media.shape
    h = np.tile(np.arange(1, H + 1), B)
    i = np.repeat(b["i"], H)
    fechas_ext = D.cal.index
    df = pd.DataFrame({
        "modelo": modelo,
        "ruta": np.array(D.rutas)[np.repeat(b["r"], H)],
        "origen_fecha": fechas_ext[i],
        "h": h,
        "fecha": fechas_ext[i + h],
        "media": media.ravel().astype(float),
        "p90": p90.ravel().astype(float),
    })
    if "y" in b:
        df["y"] = b["y"].ravel().astype(float)
        df["valido"] = b["m"].ravel().astype(int)
    return df
