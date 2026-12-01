"""Comparación de todos los modelos en prueba (mismas rutas, mismos orígenes) y figuras.

Lee lo que exista en outputs/: naive, lineal, ets (referencia.py), mlp, seq (train.py),
seeds_mlp / seeds_seq (semillas.py) y search_* (busqueda.py).

Salidas:
  outputs/comparacion/tabla_modelos.csv          métricas de prueba + MASE de validación + complejidad + presupuesto
  outputs/comparacion/metricas_por_ruta.csv
  outputs/comparacion/metricas_por_tramo.csv     días 1-7, 8-14, 15-30
  figures/m1_pronostico_rutas.png                pronóstico vs. real con banda P90 (origen con más temporada alta)
  figures/m1_error_horizonte.png                 MASE por día de horizonte (1..30), cada modelo
  figures/m1_curvas_<modelo>.png                 curvas de aprendizaje con la época de parada temprana
  figures/m1_busqueda_<modelo>.png               MASE de validación de las configuraciones probadas
  figures/m1_semillas.png                        MASE de prueba en las 30 semillas (cajas) vs. referencias

Uso:
  python models/modulo1/evaluar.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import base_parser, load_config, load_table, out_dir  # noqa: E402
from metricas import evaluar  # noqa: E402

MODELOS = ["naive", "lineal", "ets", "mlp", "seq"]
REFERENCIAS = {"naive", "lineal", "ets"}
NOMBRES = {"naive": "Ingenuo estacional", "lineal": "Regresión lineal", "ets": "Holt-Winters",
           "mlp": "MLP", "seq": "Secuencial"}


def cargar(cfg) -> tuple[dict, dict]:
    runs, preds = {}, {}
    for m in MODELOS:
        f = out_dir(cfg, "runs", m) / "metricas.json"
        if f.exists():
            runs[m] = json.loads(f.read_text(encoding="utf-8"))
            try:
                preds[m] = load_table(out_dir(cfg, "predicciones") / f"{m}_test")
            except FileNotFoundError:
                pass
    if not runs:
        raise SystemExit("No hay modelos entrenados: corran referencia.py y train.py primero.")
    return runs, preds


def mejores(runs: dict) -> tuple[str | None, str | None]:
    """Mejor red y mejor referencia según MASE de VALIDACIÓN (no de prueba)."""
    redes = {m: r for m, r in runs.items() if m not in REFERENCIAS}
    refs = {m: r for m, r in runs.items() if m in REFERENCIAS}
    f = lambda d: min(d, key=lambda m: d[m]["val"]["MASE"]) if d else None  # noqa: E731
    return f(redes), f(refs)


def tabla(cfg, runs) -> pd.DataFrame:
    filas = []
    for m, r in runs.items():
        presupuesto = r.get("configuraciones_entrenadas", 1)
        seg = r.get("segundos", r.get("segundos_entrenamiento", np.nan))
        sf = out_dir(cfg, "search", m) / "resumen.json"
        if sf.exists():
            s = json.loads(sf.read_text(encoding="utf-8"))
            presupuesto, seg = s["configuraciones_entrenadas"], s["segundos_totales"] + seg
        fila = {"modelo": NOMBRES.get(m, m), "clave": m, "val_MASE": r["val"]["MASE"],
                **{f"test_{k}": r["test"].get(k) for k in ["MASE", "MAE", "RMSE", "cobertura", "pinball",
                                                          "MASE_h1-7", "MASE_h8-14", "MASE_h15-30"]},
                "parametros_entrenables": r.get("parametros_entrenables"),
                "configuraciones_entrenadas": presupuesto, "segundos_totales": seg}
        rf = out_dir(cfg, "runs", f"seeds_{m}") / "resumen.json"
        if rf.exists():
            s = json.loads(rf.read_text(encoding="utf-8"))["resumen"]["MASE"]
            fila.update({"semillas_MASE_media": s["media"], "semillas_MASE_desv": s["desv_est"],
                         "semillas_MASE_min": s["min"], "semillas_MASE_max": s["max"]})
        filas.append(fila)
    return pd.DataFrame(filas)


def origen_temporada(D_cal: pd.DataFrame, pred: pd.DataFrame) -> pd.Timestamp:
    """Origen de prueba cuya ventana de 30 días tiene más días de temporada alta."""
    org = pred[["origen_fecha", "fecha"]].drop_duplicates()
    org = org.assign(ta=D_cal.reindex(org["fecha"])["temporada_alta"].to_numpy())
    return org.groupby("origen_fecha")["ta"].sum().idxmax()


def fig_pronostico(preds, red, ref, cal, etq, path, cfg):
    usados = [m for m in (red, ref) if m in preds]
    if not usados:
        return None
    base = preds[usados[0]]
    o = origen_temporada(cal, base)
    rutas = list(dict.fromkeys(base["ruta"]))
    serie = load_table(out_dir(cfg, "datos") / "series_diarias")
    fig, axs = plt.subplots(len(rutas), 1, figsize=(11, 2.6 * len(rutas)), squeeze=False)
    for ax, rt in zip(axs[:, 0], rutas):
        real = serie[(serie.ruta == rt) & (serie.fecha > o - pd.Timedelta(days=28))
                     & (serie.fecha <= o + pd.Timedelta(days=30))]
        ax.plot(real.fecha, real.pasajeros, color="k", lw=1.2, label="real")
        for j, m in enumerate(usados):
            p = preds[m]
            p = p[(p.ruta == rt) & (p.origen_fecha == o)]
            ax.plot(p.fecha, p.media, color=f"C{j}", lw=1.3, label=f"{NOMBRES.get(m, m)} (media)")
            ax.fill_between(p.fecha, p.media, p.p90, color=f"C{j}", alpha=0.15, label=f"{NOMBRES.get(m, m)} hasta P90")
        ta = cal.loc[(cal.index > o) & (cal.index <= o + pd.Timedelta(days=30)) & (cal.temporada_alta == 1)].index
        for d in ta:
            ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="C3", alpha=0.07, lw=0)
        ax.axvline(o, color="0.5", ls=":", lw=1)
        ax.set_title(f"{etq.get(rt, rt)} — origen {o.date()} (sombreado: temporada alta)", fontsize=9, loc="left")
        ax.set_ylabel("pasajeros/día")
    axs[0, 0].legend(fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return o


def fig_horizonte(cfg, runs, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    for m in runs:
        f = out_dir(cfg, "runs", m) / "error_por_h.csv"
        if f.exists():
            e = pd.read_csv(f)
            ax.plot(e["h"], e["MASE"], marker=".", label=NOMBRES.get(m, m),
                    ls="--" if m in REFERENCIAS else "-")
    for x in (7.5, 14.5):
        ax.axvline(x, color="0.8", lw=0.8)
    ax.set_xlabel("día de horizonte h")
    ax.set_ylabel("MASE (prueba)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_curvas(cfg, m, path):
    f = out_dir(cfg, "runs", m) / "historia.csv"
    if not f.exists():
        return
    h = pd.read_csv(f)
    grupos = list(dict.fromkeys(h["grupo"]))[:6]
    fig, axs = plt.subplots(1, len(grupos), figsize=(5 * len(grupos), 3.5), squeeze=False)
    for ax, g in zip(axs[0], grupos):
        x = h[h.grupo == g]
        ax.plot(x.epoca, x.perdida_train, label="entrenamiento")
        ax.plot(x.epoca, x.perdida_val, label="validación")
        best = x.loc[x.perdida_val.idxmin(), "epoca"]
        ax.axvline(best, color="C3", ls="--", lw=1, label=f"parada temprana (época {best})")
        ax.set_title(f"{NOMBRES.get(m, m)} — {g}", fontsize=9)
        ax.set_xlabel("época")
        ax.set_ylabel("pérdida")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_busqueda(cfg, m, path):
    f = out_dir(cfg, "search", m) / "resultados.csv"
    if not f.exists():
        return
    r = pd.read_csv(f).sort_values("val_MASE").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(range(len(r)), r["val_MASE"], color=["C3"] + ["C0"] * (len(r) - 1))
    ax.set_xlabel("configuración (ordenadas)")
    ax.set_ylabel("MASE validación")
    ax.set_title(f"Búsqueda aleatoria — {NOMBRES.get(m, m)} ({len(r)} configuraciones; roja = elegida)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_semillas(cfg, runs, path):
    datos, etiquetas = [], []
    for m in ("mlp", "seq"):
        f = out_dir(cfg, "runs", f"seeds_{m}") / "por_semilla.csv"
        if f.exists():
            datos.append(pd.read_csv(f)["MASE"].dropna().to_numpy())
            etiquetas.append(f"{NOMBRES[m]}\n(n={len(datos[-1])})")
    if not datos:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(datos, tick_labels=etiquetas)
    for j, m in enumerate(r for r in runs if r in REFERENCIAS):
        ax.axhline(runs[m]["test"]["MASE"], color=f"C{j + 1}", ls="--", lw=1,
                   label=f"{NOMBRES[m]} (determinista)")
    ax.set_ylabel("MASE prueba")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = load_config(args)
    cd, fd = out_dir(cfg, "comparacion"), out_dir(cfg, "figures")
    runs, preds = cargar(cfg)
    t = tabla(cfg, runs)
    t.to_csv(cd / "tabla_modelos.csv", index=False)
    print(t.drop(columns=["clave"]).round(3).to_string(index=False))

    tau = cfg["perdida"]["cuantil"]
    esc = None
    por_ruta, por_tramo = [], []
    for m, p in preds.items():
        if esc is None:
            from ventanas import cargar_datos
            D = cargar_datos(cfg)
            esc = dict(zip(D.rutas, D.escala_mase))
        r = evaluar(p, esc, tau)
        por_ruta.append(r["por_ruta"].assign(modelo=NOMBRES.get(m, m)))
        por_tramo.append(r["por_tramo"].assign(modelo=NOMBRES.get(m, m)))
    if por_ruta:
        pd.concat(por_ruta).to_csv(cd / "metricas_por_ruta.csv", index=False)
        pd.concat(por_tramo).to_csv(cd / "metricas_por_tramo.csv", index=False)
        print("\nMASE por tramo de horizonte:\n" +
              pd.concat(por_tramo).pivot(index="modelo", columns="tramo", values="MASE")
              .reindex(columns=["1-7", "8-14", "15-30"]).round(3).to_string())

    red, ref = mejores(runs)
    cal = pd.read_csv(out_dir(cfg, "datos") / "calendario.csv", parse_dates=["fecha"]).set_index("fecha")
    from descriptivo import etiquetas_rutas
    o = fig_pronostico(preds, red, ref, cal, etiquetas_rutas(cfg), fd / "m1_pronostico_rutas.png", cfg)
    fig_horizonte(cfg, runs, fd / "m1_error_horizonte.png")
    for m in ("mlp", "seq"):
        fig_curvas(cfg, m, fd / f"m1_curvas_{m}.png")
        fig_busqueda(cfg, m, fd / f"m1_busqueda_{m}.png")
    fig_semillas(cfg, runs, fd / "m1_semillas.png")
    print(f"\nMejor red (val): {red} | mejor referencia (val): {ref} | origen graficado: {o}")
    print(f"Tablas en {cd}\nFiguras en {fd}")
    (cd / "mejores.json").write_text(json.dumps({"red": red, "referencia": ref}), encoding="utf-8")


if __name__ == "__main__":
    main()
