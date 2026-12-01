"""Modelos de referencia con la MISMA partición y los MISMOS orígenes que las redes.

  naive   : ingenuo estacional. ŷ(i+h) = y(i + h - 7·⌈h/7⌉): el mismo día de la última semana observada.
  lineal  : regresión directa por horizonte (30 modelos) con rezagos + calendario del día objetivo
            + ruta (one-hot). tipo=poisson: GLM log-lineal Poisson; tipo=ridge: lineal sobre y/escala.
            Rejilla pequeña (search.space.lineal) elegida por MASE de validación.
  ets     : Holt-Winters (tendencia amortiguada + estacionalidad semanal) sobre log1p(y), reajustado
            en cada origen con la historia disponible hasta ese día (statsmodels).

P90 de los modelos de referencia: cuantil 0,9 de los residuos de validación por ruta y tramo de
horizonte, sumado al pronóstico puntual (predicción conforme dividida). Las redes, en cambio,
aprenden el cuantil con la pérdida pinball.

Uso:
  python models/modulo1/referencia.py                 # naive + lineal (+ ets si modelo.ets.usar)
  python models/modulo1/referencia.py --modelos naive lineal
  python models/modulo1/referencia.py --set modelo.lineal.tipo=ridge
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd

from common import apply_overrides, base_parser, load_config, out_dir, save_json, save_table, set_seed
from metricas import evaluar, resumen_plano
from ventanas import Datos, a_largo, cargar_datos, describir_particion, lote


# ------------------------------------------------------------------ ingenuo estacional
def pred_naive(D: Datos, split: str) -> tuple[dict, np.ndarray]:
    b = lote(D, split)
    h = np.arange(1, D.H + 1)
    idx = b["i"][:, None] + h[None, :] - 7 * np.ceil(h / 7).astype(int)[None, :]
    return b, D.Y[b["r"][:, None], idx]


# ------------------------------------------------------------------ regresión lineal directa
def _X(D: Datos, b: dict, h: int, onehot: bool) -> np.ndarray:
    partes = [b["hist"], b["fut_cal"][:, h - 1, :]]
    if onehot:
        partes.append(np.eye(D.R, dtype=np.float32)[b["r"]])
    return np.concatenate(partes, axis=1)


class Lineal:
    def __init__(self, tipo: str, alpha: float, global_: bool):
        self.tipo, self.alpha, self.global_ = tipo, alpha, global_
        self.modelos = {}

    def _nuevo(self):
        from sklearn.linear_model import PoissonRegressor, Ridge
        if self.tipo == "poisson":
            return PoissonRegressor(alpha=self.alpha, max_iter=3000)
        return Ridge(alpha=self.alpha)

    def fit(self, D: Datos):
        grupos = [None] if self.global_ else [[r] for r in range(D.R)]
        for g in grupos:
            b = lote(D, "train", g)
            for h in range(1, D.H + 1):
                X = _X(D, b, h, self.global_ and D.R > 1)
                y = b["y"][:, h - 1] / b["s"]
                w = b["m"][:, h - 1]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.modelos[(None if g is None else g[0], h)] = self._nuevo().fit(X, y, sample_weight=w)
        return self

    def predict(self, D: Datos, split: str) -> tuple[dict, np.ndarray]:
        grupos = [None] if self.global_ else [[r] for r in range(D.R)]
        bs, preds = [], []
        for g in grupos:
            b = lote(D, split, g)
            P = np.column_stack([self.modelos[(None if g is None else g[0], h)]
                                 .predict(_X(D, b, h, self.global_ and D.R > 1)) for h in range(1, D.H + 1)])
            bs.append(b)
            preds.append(np.clip(P, 0, None) * b["s"][:, None])
        b = {k: np.concatenate([x[k] for x in bs]) for k in bs[0]}
        return b, np.concatenate(preds)

    def n_parametros(self) -> int:
        return int(sum(m.coef_.size + 1 for m in self.modelos.values()))


# ------------------------------------------------------------------ Holt-Winters
def pred_ets(D: Datos, split: str, ecfg: dict) -> tuple[dict, np.ndarray]:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    b = lote(D, split)
    P = np.zeros((len(b["r"]), D.H))
    for n, (r, i) in enumerate(zip(b["r"], b["i"])):
        ini = max(0, i + 1 - int(ecfg["historia_max"]))
        y = np.log1p(D.Y[r, ini:i + 1])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = ExponentialSmoothing(y, trend=ecfg["tendencia"], damped_trend=bool(ecfg["amortiguada"]) and bool(ecfg["tendencia"]),
                                         seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
            P[n] = np.expm1(m.forecast(D.H))
        except Exception:  # noqa: BLE001  (serie degenerada: se usa el ingenuo)
            h = np.arange(1, D.H + 1)
            P[n] = D.Y[r, i + h - 7 * np.ceil(h / 7).astype(int)]
    return b, np.clip(P, 0, None)


# ------------------------------------------------------------------ cuantil por residuos de validación
def calibrar_p90(D: Datos, b_val: dict, P_val: np.ndarray, tau: float) -> np.ndarray:
    """Devuelve (R, H) con el cuantil τ de los residuos de validación por ruta y tramo."""
    res = b_val["y"] - P_val
    Q = np.zeros((D.R, D.H))
    tramos = [(0, 7), (7, 14), (14, D.H)]
    for r in range(D.R):
        sel = b_val["r"] == r
        for a, c in tramos:
            e = res[sel, a:c][b_val["m"][sel, a:c] > 0]
            Q[r, a:c] = np.quantile(e, tau) if e.size else 0.0
    return Q


def con_p90(b: dict, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return np.clip(P + Q[b["r"]], 0, None)


# ------------------------------------------------------------------ ejecución
def correr(cfg: dict, modelos: list[str], verbose: bool = True) -> dict:
    set_seed(cfg["seed"])
    tau = cfg["perdida"]["cuantil"]
    resultados = {}
    for nombre in modelos:
        t0 = time.time()
        n_conf, n_par, extra = 1, 0, {}
        if nombre == "naive":
            D = cargar_datos(cfg)
            fun = lambda split: pred_naive(D, split)  # noqa: E731
        elif nombre == "lineal":
            D, modelo, n_conf, busq = buscar_lineal(cfg, verbose)
            fun = lambda split: modelo.predict(D, split)  # noqa: E731
            n_par, extra = modelo.n_parametros(), {"busqueda": busq}
        elif nombre == "ets":
            D = cargar_datos(cfg)
            # en validación basta un origen por semana para calibrar el P90 (cada ajuste es costoso)
            D.origenes["val"] = D.origenes["val"][::7]
            fun = lambda split: pred_ets(D, split, cfg["modelo"]["ets"])  # noqa: E731
            n_par = 13 * D.R
        else:
            raise ValueError(nombre)

        b_val, P_val = fun("val")
        Q = calibrar_p90(D, b_val, P_val, tau)
        salida = {}
        for split, (b, P) in {"val": (b_val, P_val), "test": fun("test"), "futuro": fun("futuro")}.items():
            df = a_largo(D, b, P, con_p90(b, P, Q), nombre)
            save_table(df, out_dir(cfg, "predicciones") / f"{nombre}_{split}")
            salida[split] = df
        esc = dict(zip(D.rutas, D.escala_mase))
        mv, mt = evaluar(salida["val"], esc, tau), evaluar(salida["test"], esc, tau)
        seg = time.time() - t0
        rd = out_dir(cfg, "runs", nombre)
        mt["por_ruta"].to_csv(rd / "metricas_test_por_ruta.csv", index=False)
        mt["por_h"].to_csv(rd / "error_por_h.csv", index=False)
        res = {"modelo": nombre, "val": resumen_plano(mv), "test": resumen_plano(mt),
               "configuraciones_entrenadas": n_conf, "segundos": seg, "parametros_entrenables": n_par,
               "particion": describir_particion(D), "rutas": D.rutas, **extra}
        save_json(res, rd / "metricas.json")
        resultados[nombre] = res
        if verbose:
            print(f"{nombre:7s} val MASE={res['val']['MASE']:.3f} | test MASE={res['test']['MASE']:.3f} "
                  f"MAE={res['test']['MAE']:.1f} cobertura P90={res['test']['cobertura']:.2f} ({seg:.0f}s)")
    return resultados


def buscar_lineal(cfg: dict, verbose: bool):
    """Rejilla de la regresión lineal; elige por MASE de validación."""
    espacio = cfg["search"]["space"].get("lineal", {}) or {}
    claves = list(espacio)
    combos = list(itertools.product(*[espacio[k] for k in claves])) or [()]
    if cfg.get("_demo"):
        combos = combos[:2]
    tau = cfg["perdida"]["cuantil"]
    mejor, filas = None, []
    for combo in combos:
        c = apply_overrides(cfg, [f"{k}={v}" for k, v in zip(claves, combo)])
        D = cargar_datos(c)
        lc = c["modelo"]["lineal"]
        m = Lineal(lc["tipo"], float(lc["alpha"]), bool(c["modelo"]["global"])).fit(D)
        b, P = m.predict(D, "val")
        mase = evaluar(a_largo(D, b, P, P, "lineal"), dict(zip(D.rutas, D.escala_mase)), tau)["promedio_rutas"]["MASE"]
        filas.append({**dict(zip(claves, combo)), "val_MASE": mase})
        if verbose:
            print(f"   lineal {dict(zip(claves, combo))}: val MASE={mase:.4f}")
        if mejor is None or mase < mejor[0]:
            mejor = (mase, D, m, dict(zip(claves, combo)))
    pd.DataFrame(filas).to_csv(out_dir(cfg, "search", "lineal") / "resultados.csv", index=False)
    return mejor[1], mejor[2], len(combos), {"mejor": mejor[3], "val_MASE": mejor[0]}


def main():
    p = base_parser(__doc__)
    p.add_argument("--modelos", nargs="*", default=None, choices=["naive", "lineal", "ets"])
    args = p.parse_args()
    cfg = load_config(args)
    modelos = args.modelos or (["naive", "lineal"] + (["ets"] if cfg["modelo"]["ets"]["usar"] else []))
    correr(cfg, modelos)


if __name__ == "__main__":
    main()
