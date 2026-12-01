"""Paso 1. Inventario y análisis descriptivo del dataset.

Genera:
  outputs/inventario.csv                 una fila por imagen (clase, ancho, alto, brillo, contraste)
  outputs/inventario_resumen.json        imágenes por clase y resoluciones
  outputs/figures/m2_imgs_por_clase.png
  outputs/figures/m2_brillo_por_clase.png
  outputs/figures/m2_ejemplos_por_clase.png

Uso:  python models/modulo2/inventario.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import (base_parser, list_images, load_config, out_dir, resolve, save_invalid,
                    save_json, try_open_rgb)


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    data_dir = resolve(cfg["paths"]["data_dir"])
    classes = cfg["classes"]
    figs = out_dir(cfg, "figures")

    rows, invalid = [], []
    for rel, c in list_images(data_dir, classes):
        im, err = try_open_rgb(data_dir / rel)
        if err:
            invalid.append(dict(path=rel, label=c, motivo=err))
            continue
        with Image.open(data_dir / rel) as raw:
            mode = raw.mode
        w, h = im.size
        g = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
        rows.append(dict(path=rel, label=c, width=w, height=h, mode=mode,
                         brillo=float(g.mean()), contraste=float(g.std()),
                         kb=(data_dir / rel).stat().st_size / 1024))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir(cfg) / "inventario.csv", index=False)
    save_invalid(invalid, out_dir(cfg) / "imagenes_invalidas.csv")

    resumen = {
        "total_imagenes": int(len(df)),
        "imagenes_invalidas_excluidas": len(invalid),
        "por_clase": df["label"].value_counts().reindex(classes).astype(int).to_dict(),
        "resoluciones": (df["width"].astype(str) + "x" + df["height"].astype(str))
        .value_counts().head(10).astype(int).to_dict(),
        "modos_color": df["mode"].value_counts().astype(int).to_dict(),
        "brillo_medio_por_clase": df.groupby("label")["brillo"].mean().round(3).to_dict(),
    }
    save_json(resumen, out_dir(cfg) / "inventario_resumen.json")
    print(pd.Series(resumen["por_clase"]).to_string())
    print("Resoluciones más comunes:", resumen["resoluciones"])

    # Figura: imágenes por clase
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["label"].value_counts().reindex(classes)
    ax.bar(classes, counts.values, color="#4C72B0")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_ylabel("Número de imágenes")
    ax.set_title("Imágenes por clase")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(figs / "m2_imgs_por_clase.png", dpi=150)
    plt.close(fig)

    # Figura: brillo (proxy de iluminación) por clase
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([df.loc[df.label == c, "brillo"] for c in classes])
    ax.set_xticks(range(1, len(classes) + 1), classes)
    ax.set_ylabel("Brillo medio (0–1)")
    ax.set_title("Variabilidad de iluminación por clase")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(figs / "m2_brillo_por_clase.png", dpi=150)
    plt.close(fig)

    # Figura: ejemplos por clase
    rng = np.random.default_rng(cfg["seed"])
    n = 5
    fig, axes = plt.subplots(len(classes), n, figsize=(2.2 * n, 2.2 * len(classes)))
    for i, c in enumerate(classes):
        paths = df.loc[df.label == c, "path"].to_numpy()
        for j, p in enumerate(rng.choice(paths, size=min(n, len(paths)), replace=False)):
            with Image.open(data_dir / p) as im:
                axes[i, j].imshow(im.convert("RGB"))
            axes[i, j].axis("off")
        axes[i, 0].set_title(c, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "m2_ejemplos_por_clase.png", dpi=120)
    plt.close(fig)
    print(f"Listo. Figuras en {figs}")


if __name__ == "__main__":
    main()