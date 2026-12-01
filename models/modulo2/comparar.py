"""Comparación justa entre modelos: métrica principal con su variabilidad entre semillas,
número de parámetros y tiempo de cómputo.

Lee outputs/runs/seeds_scratch, seeds_finetune y baseline_<backbone>.
Genera outputs/figures/m2_comparacion_semillas.png y outputs/comparacion_modelos.csv

Uso:  python models/modulo2/comparar.py   (o --demo para usar las corridas de demostración)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import base_parser, load_config, out_dir


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    sfx = "_demo" if cfg["_demo"] else ""
    runs = out_dir(cfg, "runs")
    data, table = {}, []

    for kind, label in [("scratch", "CNN desde cero"), ("finetune", "Ajuste fino")]:
        f = runs / f"seeds_{kind}{sfx}" / "por_semilla.csv"
        if f.exists():
            d = pd.read_csv(f)
            data[label] = d
            table.append(dict(modelo=label, n_semillas=len(d),
                              f1_media=d.f1_macro.mean(), f1_desv=d.f1_macro.std(),
                              f1_min=d.f1_macro.min(), f1_max=d.f1_macro.max(),
                              acc_media=d.accuracy.mean(), acc_desv=d.accuracy.std(),
                              parametros=int(d.parametros_entrenables.iloc[0]),
                              segundos_totales=d.segundos_entrenamiento.sum()))
    bl = None
    for f in sorted(runs.glob(f"baseline_*{sfx}/metricas.json")):
        if not sfx and f.parent.name.endswith("_demo"):
            continue
        bl = json.loads(f.read_text(encoding="utf-8"))
        table.append(dict(modelo=f"Reg. logística ({bl['backbone']} congelada)", n_semillas=1,
                          f1_media=bl["f1_macro"], f1_desv=0.0, f1_min=bl["f1_macro"],
                          f1_max=bl["f1_macro"], acc_media=bl["accuracy"], acc_desv=0.0,
                          parametros=bl["parametros_entrenables"],
                          segundos_totales=bl["segundos_entrenamiento"] + bl["segundos_features"],
                          configuraciones_probadas=bl["configuraciones_probadas"]))
    for kind, label in [("scratch", "CNN desde cero"), ("finetune", "Ajuste fino")]:
        s = runs.parent / "search" / kind / "resumen.json"
        if s.exists():
            r = json.loads(s.read_text(encoding="utf-8"))
            for row in table:
                if row["modelo"] == label:
                    row["configuraciones_probadas"] = r["configuraciones_probadas"]
                    row["segundos_busqueda"] = r["segundos_totales"]

    if not table:
        print("No hay corridas todavía. Ejecute semillas.py y baseline.py primero.")
        return
    tab = pd.DataFrame(table)
    tab.to_csv(out_dir(cfg) / f"comparacion_modelos{sfx}.csv", index=False)
    print(tab.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = list(data)
    if labels:
        ax.boxplot([data[k].f1_macro for k in labels], showmeans=True)
        ax.set_xticks(range(1, len(labels) + 1), labels)
        for i, k in enumerate(labels, start=1):
            ax.scatter([i] * len(data[k]), data[k].f1_macro, alpha=0.4, s=12)
    if bl:
        ax.axhline(bl["f1_macro"], color="red", ls="--", label="Regresión logística (referencia)")
        ax.legend()
    ax.set_ylabel("F1 macro en prueba")
    ax.set_title("F1 macro entre semillas independientes")
    fig.tight_layout()
    fig.savefig(out_dir(cfg, "figures") / f"m2_comparacion_semillas{sfx}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
