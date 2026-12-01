"""Análisis descriptivo y contraste de hipótesis sobre qué determina la demanda.

Figuras (outputs/figures/):
  m1_series_rutas.png            serie diaria de cada ruta (+ media móvil de 7 días, imputados y atípicos)
  m1_descomposicion_<ruta>.png   MSTL: tendencia + estacionalidad semanal + anual (STL semanal si hay < 2 años)
  m1_dia_semana.png              demanda relativa por día de la semana
  m1_mensual.png                 pasajeros por mes (tendencia, pandemia y recuperación)
  m1_efectos_calendario.png      razones de tasas (IRR) con IC 95 % por hipótesis y ruta

Hipótesis (outputs/descriptivo/hipotesis.csv): por ruta se ajusta un GLM binomial negativo
  log E[y_t] = β0 + Σ β_dow + β·festivo + β·fin_semana_largo + ... + tendencia + armónico anual
y cada hipótesis se contrasta con una razón de verosimilitudes (modelo completo vs. sin ese término).
Se confirma si p < 0,05 y el IRR = exp(β) va en la dirección esperada (config: hipotesis).

Uso:
  python models/modulo1/descriptivo.py
"""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import base_parser, load_config, load_table, out_dir  # noqa: E402

DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def etiquetas_rutas(cfg) -> dict:
    r = pd.read_csv(out_dir(cfg, "datos") / "rutas.csv", dtype={"ruta": str, "origen": str, "destino": str})
    r = r.fillna("")
    return {x.ruta: (f"{x.nombre_origen} → {x.nombre_destino}" if x.nombre_origen else x.ruta)
            for x in r.itertuples()}


def fig_series(s, cal, etq, path):
    rutas = list(dict.fromkeys(s["ruta"]))
    fig, axs = plt.subplots(len(rutas), 1, figsize=(12, 2.2 * len(rutas)), sharex=True, squeeze=False)
    for ax, rt in zip(axs[:, 0], rutas):
        g = s[s.ruta == rt].set_index("fecha")
        ax.plot(g.index, g["pasajeros"], lw=0.5, color="0.6", label="diario")
        ax.plot(g.index, g["pasajeros"].rolling(7, center=True).mean(), lw=1.2, color="C0", label="media 7 días")
        ax.scatter(g.index[g.imputado == 1], g["pasajeros"][g.imputado == 1], s=10, color="C1", label="imputado", zorder=3)
        ax.scatter(g.index[g.atipico == 1], g["pasajeros"][g.atipico == 1], s=14, marker="x", color="C3", label="atípico", zorder=3)
        ax.set_title(etq.get(rt, rt), fontsize=9, loc="left")
        ax.set_ylabel("pasajeros/día")
    axs[0, 0].legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tramo_mas_largo(g: pd.DataFrame, min_hueco: int = 14) -> pd.DataFrame:
    """Tramo continuo más largo sin rachas de >= min_hueco días imputados (p. ej. evita el hueco de 2024)."""
    imp = g["imputado"].to_numpy()
    corte = np.zeros(len(g), dtype=bool)
    i = 0
    while i < len(imp):
        if imp[i]:
            j = i
            while j < len(imp) and imp[j]:
                j += 1
            if j - i >= min_hueco:
                corte[i:j] = True
            i = j
        else:
            i += 1
    seg = np.cumsum(np.r_[True, corte[1:] != corte[:-1]])
    seg[corte] = -1
    validos = pd.Series(seg[seg >= 0]).value_counts()
    return g[seg == validos.idxmax()] if len(validos) else g


def fig_descomposicion(g: pd.Series, titulo: str, path):
    from statsmodels.tsa.seasonal import MSTL, STL
    y = np.log1p(g.astype(float))
    if len(y) >= 2 * 365 + 14:
        res = MSTL(y, periods=(7, 365)).fit()
        comps = [("observado log1p(y)", y), ("tendencia", res.trend),
                 ("estacionalidad semanal", res.seasonal.iloc[:, 0]),
                 ("estacionalidad anual", res.seasonal.iloc[:, 1]), ("residuo", res.resid)]
    else:
        res = STL(y, period=7, robust=True).fit()
        comps = [("observado log1p(y)", y), ("tendencia", res.trend),
                 ("estacionalidad semanal", res.seasonal), ("residuo", res.resid)]
        print(f"   ({titulo}: menos de 2 años de datos -> solo estacionalidad semanal)")
    fig, axs = plt.subplots(len(comps), 1, figsize=(12, 1.8 * len(comps)), sharex=True)
    for ax, (n, c) in zip(axs, comps):
        ax.plot(c.index, c.values, lw=0.7)
        ax.set_ylabel(n, fontsize=8)
    axs[0].set_title(f"Descomposición — {titulo}", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_dia_semana(s, etq, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for rt, g in s[s.imputado == 0].groupby("ruta", sort=False):
        m = g.groupby(g.fecha.dt.dayofweek)["pasajeros"].mean()
        ax.plot(DIAS, m / m.mean(), marker="o", label=etq.get(rt, rt))
    ax.axhline(1, color="0.5", lw=0.8, ls="--")
    ax.set_ylabel("demanda relativa (1 = promedio)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_mensual(s, cfg, etq, path):
    fig, ax = plt.subplots(figsize=(12, 4))
    for rt, g in s.groupby("ruta", sort=False):
        m = g.set_index("fecha")["pasajeros"].resample("MS").sum()
        ax.plot(m.index, m.values, marker=".", label=etq.get(rt, rt))
    pand = cfg["calendario"].get("pandemia", {}) or {}
    for nombre, color in (("cierre", "C3"), ("recuperacion", "C1")):
        if pand.get(nombre):
            ax.axvspan(pd.Timestamp(pand[nombre][0]), pd.Timestamp(pand[nombre][1]), color=color, alpha=0.1,
                       label=f"pandemia: {nombre}")
    ax.set_ylabel("pasajeros/mes")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ hipótesis
def _diseno(g: pd.DataFrame, cal: pd.DataFrame, terminos: list[str]) -> pd.DataFrame:
    c = cal.loc[g["fecha"]].reset_index(drop=True)
    X = pd.DataFrame({"const": 1.0}, index=range(len(g)))
    for d in range(1, 7):
        X[f"dow_{DIAS[d]}"] = (c["dow"] == d).astype(float)
    for t in terminos:
        X[t] = c[t].astype(float)
    X["tendencia_anios"] = (g["fecha"].reset_index(drop=True) - g["fecha"].min()).dt.days / 365.25
    X["doy_sin"], X["doy_cos"] = c["doy_sin"], c["doy_cos"]
    return X.loc[:, X.std() > 0].assign(const=1.0)


def _ajustar(y, X):
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = sm.NegativeBinomial(y, X).fit(disp=0, maxiter=500)
            if np.isfinite(res.llf):
                return res, "NB2"
        except Exception:  # noqa: BLE001
            pass
        return sm.GLM(y, X, family=sm.families.Poisson()).fit(), "Poisson"


def hipotesis(s, cal, cfg, etq) -> pd.DataFrame:
    esperado = cfg["hipotesis"]
    terminos = list(esperado)
    filas = []
    for rt, g in s[s.imputado == 0].groupby("ruta", sort=False):
        g = g.reset_index(drop=True)
        y = g["pasajeros"].round().astype(int).to_numpy()
        X = _diseno(g, cal, terminos)
        full, fam = _ajustar(y, X)
        ci = full.conf_int()
        grupos = {"dia_semana": [c for c in X.columns if c.startswith("dow_")]}
        grupos.update({t: [t] for t in terminos if t in X.columns})
        for nombre, cols in grupos.items():
            red, _ = _ajustar(y, X.drop(columns=cols))
            lr = max(0.0, 2 * (full.llf - red.llf))
            pval = float(stats.chi2.sf(lr, len(cols)))
            if nombre == "dia_semana":
                irr = np.exp(full.params[cols])
                filas.append({"ruta": rt, "etiqueta": etq.get(rt, rt), "hipotesis": nombre, "familia": fam,
                              "IRR": float(irr.max() / irr.clip(lower=1e-9).min()),
                              "IC95_inf": np.nan, "IC95_sup": np.nan, "p_LR": pval, "esperado": "≠",
                              "se_confirma": pval < 0.05,
                              "nota": "IRR = razón entre el día de la semana más alto y el más bajo"})
                continue
            b = full.params[nombre]
            irr, lo, hi = np.exp(b), np.exp(ci.loc[nombre, 0]), np.exp(ci.loc[nombre, 1])
            dir_ok = (irr > 1) if esperado[nombre] == "+" else (irr < 1)
            filas.append({"ruta": rt, "etiqueta": etq.get(rt, rt), "hipotesis": nombre, "familia": fam,
                          "IRR": float(irr), "IC95_inf": float(lo), "IC95_sup": float(hi), "p_LR": pval,
                          "esperado": esperado[nombre], "se_confirma": bool(pval < 0.05 and dir_ok), "nota": ""})
        no_est = [t for t in terminos if t not in X.columns]
        for t in no_est:
            filas.append({"ruta": rt, "etiqueta": etq.get(rt, rt), "hipotesis": t, "familia": fam, "IRR": np.nan,
                          "IC95_inf": np.nan, "IC95_sup": np.nan, "p_LR": np.nan, "esperado": esperado[t],
                          "se_confirma": np.nan, "nota": "no estimable: el periodo no contiene ese evento"})
    return pd.DataFrame(filas)


def fig_efectos(h: pd.DataFrame, path):
    h = h[h.hipotesis != "dia_semana"].dropna(subset=["IRR"])
    if h.empty:
        return
    terms = list(dict.fromkeys(h.hipotesis))
    rutas = list(dict.fromkeys(h.etiqueta))
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(terms) * max(1, len(rutas)) ** 0.5 + 2))
    ancho = 0.8 / len(rutas)
    for j, rt in enumerate(rutas):
        g = h[h.etiqueta == rt].set_index("hipotesis").reindex(terms)
        ypos = np.arange(len(terms)) + j * ancho
        ax.errorbar(g["IRR"], ypos, xerr=[g["IRR"] - g["IC95_inf"], g["IC95_sup"] - g["IRR"]],
                    fmt="o", ms=3, capsize=2, label=rt)
    ax.axvline(1, color="0.4", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(np.arange(len(terms)) + 0.4 - ancho / 2)
    ax.set_yticklabels(terms)
    ax.set_xlabel("razón de tasas (IRR) con IC 95 %  —  >1 aumenta la demanda")
    ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--sin-hipotesis", action="store_true", help="Omite los GLM (más rápido)")
    args = p.parse_args()
    cfg = load_config(args)
    s = load_table(out_dir(cfg, "datos") / "series_diarias")
    cal = pd.read_csv(out_dir(cfg, "datos") / "calendario.csv", parse_dates=["fecha"]).set_index("fecha")
    etq = etiquetas_rutas(cfg)
    fd, dd = out_dir(cfg, "figures"), out_dir(cfg, "descriptivo")

    fig_series(s, cal, etq, fd / "m1_series_rutas.png")
    fig_dia_semana(s, etq, fd / "m1_dia_semana.png")
    fig_mensual(s, cfg, etq, fd / "m1_mensual.png")
    for rt in list(dict.fromkeys(s["ruta"]))[:2]:
        t = tramo_mas_largo(s[s.ruta == rt].sort_values("fecha"))
        g = t.set_index("fecha")["pasajeros"]
        titulo = f"{etq.get(rt, rt)} ({t.fecha.min().date()} a {t.fecha.max().date()})"
        fig_descomposicion(g, titulo, fd / f"m1_descomposicion_{rt}.png")

    resumen = s.groupby("ruta").agg(media=("pasajeros", "mean"), desv=("pasajeros", "std"),
                                    p50=("pasajeros", "median"), max=("pasajeros", "max"),
                                    dias_cero=("pasajeros", lambda x: int((x == 0).sum())))
    resumen["dispersion_var_media"] = resumen["desv"] ** 2 / resumen["media"]
    resumen.to_csv(dd / "resumen_por_ruta.csv")
    print("Resumen (var/media >> 1 indica sobredispersión frente a Poisson):\n" + resumen.round(2).to_string())

    if not args.sin_hipotesis:
        h = hipotesis(s, cal, cfg, etq)
        h.to_csv(dd / "hipotesis.csv", index=False)
        fig_efectos(h, fd / "m1_efectos_calendario.png")
        conf = h.dropna(subset=["se_confirma"]).assign(si=lambda d: d["se_confirma"].astype(bool).astype(int))
        tabla = conf.groupby("hipotesis", sort=False)["si"].agg(confirmada_en="sum", rutas="size")
        tabla.to_csv(dd / "hipotesis_resumen.csv")
        print("\nHipótesis confirmadas (número de rutas):\n" + tabla.to_string())
    print(f"\nFiguras en {fd}")


if __name__ == "__main__":
    main()
