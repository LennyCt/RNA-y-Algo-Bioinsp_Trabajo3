"""Resumen de la arquitectura (capas, forma de salida, activación, parámetros) para el
diagrama del reporte. No requiere paquetes adicionales.

Uso:
  python models/modulo2/arquitectura.py --model scratch
  python models/modulo2/arquitectura.py --model finetune --config models/modulo2/outputs/search/finetune/mejor_config.yaml
"""
from __future__ import annotations

import pandas as pd
import torch

from common import base_parser, load_config, out_dir
from nets import build_model, count_params


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], required=True)
    args = p.parse_args()
    cfg = load_config(args)
    model = build_model(args.model, cfg).eval()
    rows = []

    def hook(name):
        def f(m, i, o):
            rows.append(dict(capa=name, tipo=type(m).__name__,
                             salida=tuple(o.shape[1:]) if torch.is_tensor(o) else "",
                             parametros=sum(q.numel() for q in m.parameters(recurse=False))))
        return f

    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
          if len(list(m.children())) == 0]
    s = cfg["data"]["img_size"]
    with torch.no_grad():
        model(torch.zeros(1, 3, s, s))
    for h in hs:
        h.remove()
    df = pd.DataFrame(rows)
    name = args.model + (f"_{cfg['model']['finetune']['backbone']}" if args.model == "finetune" else "")
    df.to_csv(out_dir(cfg) / f"arquitectura_{name}.csv", index=False)
    pd.set_option("display.max_rows", 400)
    print(df.to_string(index=False))
    print(f"\nEntrada: (3, {s}, {s})  ->  salida: {len(cfg['classes'])} clases (softmax)")
    print(f"Parámetros entrenables: {count_params(model):,}")


if __name__ == "__main__":
    main()
