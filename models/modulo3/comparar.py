"""Paso 10. Comparación justa entre modelos: 30 semillas, presupuesto de búsqueda y complejidad.

Uso:
  python models/modulo3/comparar.py

Produce: figures/m3_comparacion_semillas.png (diagramas de caja de NDCG@K en prueba)
         outputs/comparacion/tabla_modelos.csv (media, desv., mín., máx., parámetros, configuraciones, tiempo)
         outputs/comparacion/prueba_pareada.json (red vs. cada referencia, por usuario, semilla 42)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import base_parser, fig_dir, fig_name, load_config, load_json, out_dir, save_json
from evaluar import CLAVES, cargar_resultados


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    k = cfg["eval"]["k"]
    ps = pd.read_csv(out_dir(cfg, "semillas") / "por_semilla.csv")
    orden = list(CLAVES.values())
    cdir = out_dir(cfg, "comparacion")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for a, col, tit in [(ax[0], f"ndcg@{k}", "Usuarios conocidos"), (ax[1], f"ndcg@{k}_nuevos", "Usuarios nuevos")]:
        datos = [ps.loc[ps["modelo"] == m, col].values for m in orden]
        a.boxplot(datos, tick_labels=[m.replace(" (", "\n(") for m in orden])
        a.axhline(np.mean(datos[0]), color="gray", ls="--", lw=1, label="media del recomendador aleatorio")
        a.set(title=f"{tit}: NDCG@{k} en prueba, {ps['semilla'].nunique()} semillas", ylabel=f"NDCG@{k}")
        a.tick_params(axis="x", labelsize=8)
        a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "comparacion_semillas.png"), dpi=150); plt.close(fig)

    # tabla: variabilidad + presupuesto + complejidad
    ref = load_json(out_dir(cfg, "referencia") / "resumen.json")["presupuesto"]
    bus = load_json(out_dir(cfg, "search") / "presupuesto.json")
    filas = []
    for m in orden:
        d = ps[ps["modelo"] == m]
        fila = {"modelo": m, "parametros_entrenables": int(d["parametros"].iloc[0])}
        for col in [f"ndcg@{k}", f"recall@{k}", f"precision@{k}", f"ndcg@{k}_nuevos", f"cobertura@{k}"]:
            fila.update({f"{col}_media": d[col].mean(), f"{col}_desv": d[col].std(ddof=1),
                         f"{col}_min": d[col].min(), f"{col}_max": d[col].max()})
        if m in ref:
            fila.update({"configuraciones_busqueda": ref[m]["configuraciones"], "tiempo_busqueda_s": ref[m]["tiempo_s"]})
        else:
            fila.update({"configuraciones_busqueda": bus["configuraciones"], "tiempo_busqueda_s": bus["tiempo_total_s"]})
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(cdir / "tabla_modelos.csv", index=False)

    # prueba pareada por usuario (semilla del config): ¿la red supera a cada referencia?
    pu, _ = cargar_resultados(cfg)
    nn = pu["dos_torres"].set_index("UserID")[f"ndcg@{k}"]
    pruebas = {}
    for c in CLAVES:
        if c == "dos_torres":
            continue
        ref_ = pu[c].set_index("UserID")[f"ndcg@{k}"].loc[nn.index]
        dif = nn.values - ref_.values
        w = stats.wilcoxon(nn.values, ref_.values, zero_method="zsplit") if np.any(dif != 0) else None
        rng = np.random.default_rng(cfg["seed"])
        boot = dif[rng.integers(0, len(dif), (cfg["eval"]["n_bootstrap"], len(dif)))].mean(1)
        pruebas[CLAVES[c]] = {"diferencia_media_ndcg": float(dif.mean()),
                              "ic95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                              "usuarios_distintos": int((dif != 0).sum()),
                              "p_wilcoxon": float(w.pvalue) if w else 1.0}
    # entre semillas: Mann-Whitney de NDCG de la red vs. cada referencia
    for m in orden[:-1]:
        a = ps.loc[ps["modelo"] == orden[-1], f"ndcg@{k}"]
        b = ps.loc[ps["modelo"] == m, f"ndcg@{k}"]
        pruebas[m]["p_mannwhitney_30_semillas"] = float(stats.mannwhitneyu(a, b, alternative="greater").pvalue) \
            if a.std() + b.std() > 0 else float("nan")
    save_json(pruebas, cdir / "prueba_pareada.json")
    with pd.option_context("display.width", 220, "display.precision", 4):
        print(tabla[["modelo", "parametros_entrenables", f"ndcg@{k}_media", f"ndcg@{k}_desv", f"ndcg@{k}_min",
                     f"ndcg@{k}_max", f"ndcg@{k}_nuevos_media", "configuraciones_busqueda",
                     "tiempo_busqueda_s"]].to_string(index=False))
        for m, p in pruebas.items():
            print(f"red - {m}: {p}")


if __name__ == "__main__":
    main()
