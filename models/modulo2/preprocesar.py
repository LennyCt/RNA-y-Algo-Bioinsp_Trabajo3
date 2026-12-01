"""Paso 2b. Genera la versión procesada de las imágenes que usan los modelos.

Cada imagen válida de split.csv se reescala a cache_size x cache_size (256 por defecto) y se
guarda en paths.cache_dir con la misma ruta relativa. Ventajas:
  - Entrenar es mucho más rápido: varias fotos de celular miden 3072x4096 y decodificarlas
    en cada época domina el tiempo.
  - El enunciado exige que los datos procesados estén en el repositorio: esta carpeta
    (~150 MB) es la que se versiona; las originales no.

El reescalado a cuadrado es el mismo que aplica el modelo (Resize((s, s)) en nets.py), así que
no cambia lo que ve la red; solo se hace una vez en vez de en cada época.

Uso:  python models/modulo2/preprocesar.py
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image

from common import base_parser, load_config, out_dir, resolve, save_json


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    src = resolve(cfg["paths"]["data_dir"])
    dst = resolve(cfg["paths"]["cache_dir"])
    size = cfg["data"]["cache_size"]
    df = pd.read_csv(out_dir(cfg, "splits") / "split.csv")
    marker = dst / "LISTO.json"
    if marker.exists():
        marker.unlink()

    def work(rel: str):
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src / rel) as im:
            im = im.convert("RGB").resize((size, size), Image.BILINEAR)
            if out.suffix.lower() == ".png":
                im.save(out, optimize=True)
            else:
                im.save(out, quality=95)
        return out.stat().st_size

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        sizes = list(ex.map(work, df["path"]))
    mb = sum(sizes) / 2**20
    save_json({"imagenes": len(df), "tamano": size, "mb": round(mb, 1),
               "origen": cfg["paths"]["data_dir"], "segundos": round(time.time() - t0, 1)}, marker)
    print(f"{len(df)} imágenes procesadas a {size}x{size} ({mb:.0f} MB) en {time.time() - t0:.0f} s -> {dst}")


if __name__ == "__main__":
    main()
