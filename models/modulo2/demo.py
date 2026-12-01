"""Demostración del Módulo 2 con un solo comando (< 2 minutos con GPU).

Requiere que outputs/splits/split.csv exista (se versiona en el repositorio).
Ejecuta: referencia (regresión logística) -> red (scratch o finetune) -> evaluación.

Uso:
  python models/modulo2/demo.py
  python models/modulo2/demo.py --model scratch --set train.lr=0.003
"""
from __future__ import annotations

import subprocess
import sys
import time

from common import MODULE_DIR, base_parser


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], default="finetune")
    args = p.parse_args()
    extra = ["--config", args.config] + (["--set", *args.set] if args.set else [])
    steps = [
        ["baseline.py", "--demo", *extra],
        ["train.py", "--model", args.model, "--demo", *extra],
        ["evaluar.py", "--run", f"{args.model}_demo", "--demo", *extra],
    ]
    from common import load_config, resolve
    cfg = load_config(args)
    if not (resolve(cfg["paths"]["cache_dir"]) / "LISTO.json").exists():
        print("Aviso: faltan las imágenes procesadas; la demo será lenta. "
              "Corran antes: python models/modulo2/preprocesar.py")
    t0 = time.time()
    for s in steps:
        print(f"\n>>> python {' '.join(s)}", flush=True)
        subprocess.run([sys.executable, str(MODULE_DIR / s[0]), *s[1:]], check=True)
    print(f"\nDemostración completa en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
