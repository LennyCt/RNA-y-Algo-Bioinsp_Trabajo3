"""Experimento de fuga: ¿cuánto infla la métrica una partición aleatoria?

Entrena la misma red, con la misma configuración, las mismas semillas y el mismo número de
imágenes por partición, en dos particiones:
  - por sesión (split.csv): grupos completos en una sola partición (la que usa el trabajo);
  - aleatoria estratificada por clase: ignora duplicados y sesiones.
Además cuantifica, en la partición aleatoria, cuántas imágenes de prueba tienen un duplicado
estricto o una imagen de la misma sesión en entrenamiento.

Salidas:
  outputs/splits/split_aleatorio.csv
  outputs/fuga/resultados.csv, outputs/fuga/resumen.json
  outputs/figures/m2_fuga_particion.png

Uso:
  python models/modulo2/fuga.py                       (finetune, 3 semillas)
  python models/modulo2/fuga.py --model scratch --semillas 5
  python models/modulo2/fuga.py --config models/modulo2/outputs/search/finetune/mejor_config.yaml
  python models/modulo2/fuga.py --demo
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import apply_overrides, base_parser, load_config, out_dir, save_json
from train import run


def random_split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Partición aleatoria estratificada con los mismos tamaños que la partición por sesión."""
    n_test, n_val = (df.split == "test").sum(), (df.split == "val").sum()
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=n_test, stratify=df.label, random_state=seed)
    train, val = train_test_split(rest, test_size=n_val, stratify=df.label.iloc[rest], random_state=seed)
    out = df.copy()
    out.loc[out.index[train], "split"] = "train"
    out.loc[out.index[val], "split"] = "val"
    out.loc[out.index[test], "split"] = "test"
    return out


def contamination(df: pd.DataFrame, pairs: pd.DataFrame | None) -> dict:
    """Fracción de imágenes de prueba con 'parientes' en entrenamiento."""
    tr = df[df.split == "train"]
    te = df[df.split == "test"]
    res = {"test_con_sesion_en_train": float(te.group.isin(set(tr.group)).mean())}
    if pairs is not None and len(pairs):
        sp = df.set_index("path")["split"]
        a, b = pairs.path_i.map(sp), pairs.path_j.map(sp)
        cross = pd.concat([pairs.path_i[(a == "test") & (b == "train")],
                           pairs.path_j[(b == "test") & (a == "train")]])
        res["test_con_duplicado_estricto_en_train"] = float(te.path.isin(set(cross)).mean())
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], default="finetune")
    p.add_argument("--semillas", type=int, default=3)
    args = p.parse_args()
    cfg = load_config(args)
    sdir = out_dir(cfg, "splits")
    fdir = out_dir(cfg, "fuga" + ("_demo" if cfg["_demo"] else ""))
    n_seeds = 1 if cfg["_demo"] else args.semillas

    df = pd.read_csv(sdir / "split.csv")
    rnd = random_split(df, cfg["seed"])
    rnd_file = sdir / "split_aleatorio.csv"
    rnd.to_csv(rnd_file, index=False)
    pairs_file = sdir / "pares_duplicados.csv"
    pairs = pd.read_csv(pairs_file) if pairs_file.exists() else None
    cont = {"sesion": contamination(df, pairs), "aleatoria": contamination(rnd, pairs)}
    print("Contaminación de la prueba:", json.dumps(cont, indent=2))

    rows = []
    for name, file in [("sesion", None), ("aleatoria", str(rnd_file))]:
        c = apply_overrides(cfg, [])
        if file:
            c["paths"]["split_file"] = file      # asignación directa: la ruta puede tener ':' o '\\'

        for seed in range(n_seeds):
            tag = f"fuga_{args.model}{'_demo' if cfg['_demo'] else ''}/{name}_seed{seed:02d}"
            res = run(c, args.model, seed, tag, save_model=False, verbose=False)
            print(f"partición {name:<9} semilla {seed}: val F1={res['val_f1_mejor']:.4f}  "
                  f"test F1={res['f1_macro']:.4f}  acc={res['accuracy']:.4f}")
            rows.append(dict(particion=name, semilla=seed, val_f1=res["val_f1_mejor"],
                             test_f1=res["f1_macro"], test_acc=res["accuracy"]))

    r = pd.DataFrame(rows)
    r.to_csv(fdir / "resultados.csv", index=False)
    summ = r.groupby("particion")[["val_f1", "test_f1", "test_acc"]].agg(["mean", "std"])
    print(summ.round(4))
    infl = r[r.particion == "aleatoria"].test_f1.mean() - r[r.particion == "sesion"].test_f1.mean()
    save_json({"modelo": args.model, "semillas": n_seeds, "contaminacion": cont,
               "inflacion_f1_test": float(infl),
               "resumen": {k: {f"{a}_{b}": float(v) for (a, b), v in row.items()}
                           for k, row in summ.iterrows()}}, fdir / "resumen.json")
    print(f"\nLa partición aleatoria infla el F1 macro de prueba en {infl:+.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    order = ["sesion", "aleatoria"]
    labels = ["Por sesión\n(sin fuga)", "Aleatoria\n(con fuga)"]
    m = r.groupby("particion").test_f1.mean().reindex(order)
    sd = r.groupby("particion").test_f1.std().reindex(order).fillna(0)
    ax[0].bar(labels, m, yerr=sd, capsize=5, color=["#4C72B0", "#C44E52"])
    for i, k in enumerate(order):
        pts = r[r.particion == k].test_f1
        ax[0].scatter([i] * len(pts), pts, color="black", s=12, zorder=3)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("F1 macro en prueba")
    ax[0].set_title(f"Misma red ({args.model}), distinta partición")
    keys = [("test_con_sesion_en_train", "con su sesión\nen entrenamiento"),
            ("test_con_duplicado_estricto_en_train", "con un duplicado\nestricto en entren.")]
    keys = [k for k in keys if k[0] in cont["aleatoria"]]
    xx = np.arange(len(keys))
    ax[1].bar(xx - 0.2, [cont["sesion"][k] for k, _ in keys], 0.4, label="por sesión", color="#4C72B0")
    ax[1].bar(xx + 0.2, [cont["aleatoria"][k] for k, _ in keys], 0.4, label="aleatoria", color="#C44E52")
    ax[1].set_xticks(xx, [t for _, t in keys])
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("Fracción de imágenes de prueba")
    ax[1].set_title("Contaminación de la prueba")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir(cfg, "figures") / f"m2_fuga_particion{'_demo' if cfg['_demo'] else ''}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
