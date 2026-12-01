"""Demostración del Módulo 1 con un solo comando (< 2 minutos en CPU).

Usa 2 rutas (una ruta y su regreso), pocas épocas y sin Holt-Winters. Escribe en
outputs/demo/ para no pisar los resultados completos. Si ya existen outputs/datos/ (preparar.py
corrido), los reutiliza; si no, corre preparar.py.

Uso:
  python models/modulo1/demo.py
  python models/modulo1/demo.py --set modelo.seq.tipo=lstm perdida.puntual=negbin
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

from common import MODULE_DIR, base_parser, load_config, resolve


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = load_config(argparse_demo(args))
    base_datos = resolve(cfg["_out_dir_base"]) / "datos"
    demo_datos = resolve(cfg["paths"]["out_dir"]) / "datos"
    extra = ["--config", args.config, "--demo"] + (["--set", *args.set] if args.set else [])

    pasos = []
    if not demo_datos.exists() and (base_datos / "calendario.csv").exists():
        shutil.copytree(base_datos, demo_datos)
        print(f"Reutilizando {base_datos}")
    elif not demo_datos.exists():
        pasos.append(("preparar.py", []))
    pasos += [("referencia.py", ["--modelos", "naive", "lineal"]),
              ("train.py", ["--model", "mlp"]),
              ("train.py", ["--model", "seq"]),
              ("evaluar.py", []),
              ("negocio.py", [])]
    t0 = time.time()
    for script, a in pasos:
        print(f"\n===== {script} {' '.join(a)}  ({time.time() - t0:.0f}s)")
        r = subprocess.run([sys.executable, str(MODULE_DIR / script), *a, *extra])
        if r.returncode != 0:
            sys.exit(f"Falló {script}")
    print(f"\nDemo terminada en {time.time() - t0:.0f}s. Resultados en {resolve(cfg['paths']['out_dir'])}")


def argparse_demo(args):
    args.demo = True
    return args


if __name__ == "__main__":
    main()
