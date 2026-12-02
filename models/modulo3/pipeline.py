"""Corre el experimento completo del Módulo 3 con un solo comando (≈ 3 minutos en CPU).

  python models/modulo3/pipeline.py
  python models/modulo3/pipeline.py --set data.nivel_item=lugar eval.k=1 eval.k_lista=[1,2,3]   # 5 lugares
  python models/modulo3/pipeline.py --desde train      # retoma desde un paso

Pasos: preparar -> descriptivo -> particion -> referencia -> busqueda -> train (mejor config) ->
       semillas -> evaluar -> negocio -> comparar -> control_positivo
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from common import base_parser, load_config, out_dir, resolve

DIR = Path(__file__).resolve().parent
PASOS = ["preparar", "descriptivo", "particion", "referencia", "busqueda", "train", "semillas",
         "evaluar", "negocio", "comparar", "control_positivo"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--desde", choices=PASOS, default=PASOS[0])
    args = p.parse_args()
    cfg = load_config(args)
    mejor = out_dir(cfg, "search") / "mejor_config.yaml"
    pasos = PASOS[PASOS.index(args.desde):]
    if not resolve(cfg["paths"]["raw_dir"]).exists() and "preparar" in pasos:
        print("(sin datos crudos: se usan los datos procesados versionados en outputs/datos/)")
        pasos.remove("preparar")
    t0 = time.time()
    for paso in pasos:
        conf = str(mejor) if paso in ("train", "semillas") else args.config
        cmd = [sys.executable, str(DIR / f"{paso}.py"), "--config", conf]
        if args.set:
            cmd += ["--set", *args.set]
        print(f"\n===== {paso} =====", flush=True)
        t = time.time()
        subprocess.run(cmd, check=True)
        print(f"({paso}: {time.time() - t:.0f} s)")
    print(f"\nListo en {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
