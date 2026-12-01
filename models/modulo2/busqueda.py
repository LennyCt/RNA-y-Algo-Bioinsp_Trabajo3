"""Búsqueda aleatoria de hiperparámetros para una familia de redes.

Cada configuración se entrena con la misma semilla y se evalúa SOLO en validación.
Al final escribe la mejor configuración completa en outputs/search/<modelo>/mejor_config.yaml,
que luego se usa con:  python models/modulo2/semillas.py --model <modelo> --config <ese archivo>

Uso:
  python models/modulo2/busqueda.py --model scratch
  python models/modulo2/busqueda.py --model finetune --set search.n_trials=10
  python models/modulo2/busqueda.py --model scratch --demo
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common import apply_overrides, base_parser, load_config, out_dir, save_json
from train import run


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], required=True)
    args = p.parse_args()
    cfg = load_config(args)
    s = cfg["search"]
    space = s["space"][args.model]
    rng = np.random.default_rng(s["seed"])
    n_trials = 3 if cfg["_demo"] else s["n_trials"]
    sdir = out_dir(cfg, "search", args.model + ("_demo" if cfg["_demo"] else ""))

    rows, seen, t0 = [], set(), time.time()
    tries = 0
    while len(rows) < n_trials and tries < 50 * n_trials:
        tries += 1
        choice = {k: v[rng.integers(len(v))] for k, v in space.items()}
        key = yaml.safe_dump(choice, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        overrides = [f"{k}={yaml.safe_dump(v, default_flow_style=True).strip()}" for k, v in choice.items()]
        trial_cfg = apply_overrides(cfg, overrides)
        if not cfg["_demo"]:
            trial_cfg["train"]["epochs"] = s["epochs"]
        k = len(rows)
        print(f"\n=== Configuración {k + 1}/{n_trials}: {choice}")
        res = run(trial_cfg, args.model, cfg["seed"], f"search_{args.model}/trial_{k:02d}",
                  save_model=False, verbose=False, eval_test=False)
        rows.append({**{kk: str(vv) for kk, vv in choice.items()}, "trial": k,
                     "val_f1": res["val_f1_mejor"], "epoca_mejor": res["epoca_mejor"],
                     "parametros": res["parametros_entrenables"],
                     "segundos": res["segundos_entrenamiento"]})
        print(f"    val F1 macro = {res['val_f1_mejor']:.4f}")

    df = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    df.to_csv(sdir / "resultados.csv", index=False)
    best = df.iloc[0]
    best_overrides = [f"{k}={best[k]}" for k in space]
    best_cfg = apply_overrides(cfg, best_overrides)
    if not cfg["_demo"]:
        # mismo número de épocas (y por tanto el mismo calendario coseno) con que se evaluó
        best_cfg["train"]["epochs"] = s["epochs"]
    best_cfg.pop("_demo", None)
    with open(sdir / "mejor_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(best_cfg, f, allow_unicode=True, sort_keys=False)
    save_json({"modelo": args.model, "configuraciones_probadas": len(df),
               "segundos_totales": time.time() - t0, "mejor": best.to_dict()},
              sdir / "resumen.json")

    fig, ax = plt.subplots(figsize=(8, 4))
    order = df.sort_values("trial")
    ax.scatter(order["trial"], order["val_f1"], c="#4C72B0")
    ax.scatter([best["trial"]], [best["val_f1"]], c="red", s=80, label="mejor")
    ax.set_xlabel("Configuración probada")
    ax.set_ylabel("F1 macro en validación")
    ax.set_title(f"Búsqueda aleatoria — {args.model} ({len(df)} configuraciones)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir(cfg, "figures") / f"m2_busqueda_{args.model}.png", dpi=150)
    plt.close(fig)
    print(f"\nMejor configuración (val F1={best['val_f1']:.4f}) guardada en {sdir / 'mejor_config.yaml'}")


if __name__ == "__main__":
    main()
