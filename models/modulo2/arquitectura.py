"""Diagrama y tabla de la arquitectura de una red: etapas, forma de salida, capas que contiene
(convoluciones, normalización, activaciones...) y parámetros entrenables. No requiere paquetes
adicionales: el diagrama se dibuja con matplotlib a partir de una pasada con un tensor de prueba.

Salidas:
  outputs/arquitectura_<nombre>.csv          una fila por capa hoja (detalle completo)
  outputs/figures/m2_arquitectura_<nombre>.png  diagrama por etapas

Uso:
  python models/modulo2/arquitectura.py --model scratch
  python models/modulo2/arquitectura.py --model finetune --config models/modulo2/outputs/search/finetune/mejor_config.yaml
"""
from __future__ import annotations

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from common import base_parser, load_config, out_dir
from nets import SmallCNN, build_model, count_params

ACTS = (nn.ReLU, nn.ReLU6, nn.SiLU, nn.Hardswish, nn.Hardsigmoid, nn.Sigmoid, nn.GELU)
COLORS = {"conv": "#DCE9F5", "pool": "#E8F3E1", "head": "#FBE5D6", "io": "#EEEEEE"}


def stages(model: nn.Module):
    """Etapas a dibujar: bloques de la CNN propia, o hijos directos de la red preentrenada
    (expandiendo `features` en EfficientNet/MobileNet)."""
    if isinstance(model, SmallCNN):
        out = [(f"bloque{i + 1}", m) for i, m in enumerate(model.features)]
        return out + [("pool_global", model.pool), ("cabeza", model.head)]
    out = []
    for name, m in model.net.named_children():
        if name == "features" and isinstance(m, nn.Sequential):
            out += [(f"features[{i}]", c) for i, c in enumerate(m)]
        else:
            out.append(("cabeza" if m is model._head or name in ("fc", "classifier") else name, m))
    return out


def describe(m: nn.Module) -> str:
    kids = list(m.children())
    if not kids:
        extra = ""
        if isinstance(m, nn.Conv2d):
            extra = f" {m.kernel_size[0]}x{m.kernel_size[1]}, {m.out_channels} filtros, paso {m.stride[0]}"
        elif isinstance(m, nn.Linear):
            extra = f" {m.in_features}->{m.out_features}"
        elif isinstance(m, nn.Dropout):
            extra = f" p={m.p}"
        elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d)):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            extra = f" {k}x{k}"
        return type(m).__name__ + extra
    c = Counter(type(k).__name__ for k in kids)
    return " + ".join(f"{n}x {t}" if n > 1 else t for t, n in c.items())


def activations(m: nn.Module) -> str:
    acts = sorted({type(x).__name__ for x in m.modules() if isinstance(x, ACTS)})
    return ", ".join(acts) if acts else "-"


def kind(name: str, m: nn.Module) -> str:
    if name == "cabeza":
        return "head"
    if isinstance(m, (nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
        return "pool"
    return "conv"


def draw(rows, title, inp, n_out, total, fname):
    n = len(rows) + 2
    fig_h = 0.62 * n + 0.8
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, n)
    ax.axis("off")
    boxes = [("Entrada", f"imagen RGB {inp}", "-", "", "io")] + \
            [(r["etapa"], r["contenido"], r["activacion"], f"{r['parametros']:,}", r["tipo"]) for r in rows] + \
            [("Salida", f"softmax sobre {n_out} clases", "Softmax", "", "io")]
    for i, (name, content, act, params, k) in enumerate(boxes):
        yy = n - i - 0.85
        ax.add_patch(plt.Rectangle((0.2, yy), 10.6, 0.7, fc=COLORS[k], ec="#555555", lw=0.8))
        ax.text(0.35, yy + 0.35, name, va="center", fontsize=8.5, weight="bold")
        ax.text(2.1, yy + 0.35, content, va="center", fontsize=7.5)
        if k != "io":
            out_shape = rows[i - 1]["salida"]
            ax.text(7.0, yy + 0.35, f"salida {out_shape}", va="center", fontsize=7.5)
            ax.text(8.7, yy + 0.35, f"act: {act}", va="center", fontsize=7.5)
            ax.text(10.7, yy + 0.35, params, va="center", ha="right", fontsize=7.5)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(5.5, yy - 0.15), xytext=(5.5, yy), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_title(f"{title}\nParámetros entrenables: {total:,}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], required=True)
    args = p.parse_args()
    cfg = load_config(args)
    model = build_model(args.model, cfg).eval()
    s = cfg["data"]["img_size"]
    name = args.model + (f"_{cfg['model']['finetune']['backbone']}" if args.model == "finetune" else "")

    # Tabla detallada por capa hoja
    leaf_rows, hooks = [], []

    def leaf_hook(nm):
        def f(m, i, o):
            leaf_rows.append(dict(capa=nm, tipo=type(m).__name__, detalle=describe(m),
                                  salida=tuple(o.shape[1:]) if torch.is_tensor(o) else "",
                                  parametros=sum(q.numel() for q in m.parameters(recurse=False))))
        return f
    for nm, m in model.named_modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(leaf_hook(nm)))

    # Formas de salida por etapa
    st = stages(model)
    shapes = {}

    def stage_hook(nm):
        def f(m, i, o):
            shapes[nm] = tuple(o.shape[1:]) if torch.is_tensor(o) else ""
        return f
    for nm, m in st:
        hooks.append(m.register_forward_hook(stage_hook(nm)))
    with torch.no_grad():
        model(torch.zeros(1, 3, s, s))
    for h in hooks:
        h.remove()

    pd.DataFrame(leaf_rows).to_csv(out_dir(cfg) / f"arquitectura_{name}.csv", index=False)
    rows = [dict(etapa=nm, contenido=describe(m), activacion=activations(m),
                 salida=shapes.get(nm, ""), parametros=sum(q.numel() for q in m.parameters()),
                 tipo=kind(nm, m)) for nm, m in st]
    total = count_params(model)
    title = ("CNN propia (desde cero)" if args.model == "scratch"
             else f"Ajuste fino de {cfg['model']['finetune']['backbone']} preentrenada en ImageNet")
    fig_path = out_dir(cfg, "figures") / f"m2_arquitectura_{name}.png"
    draw(rows, title, f"(3, {s}, {s})", len(cfg["classes"]), total, fig_path)

    print(pd.DataFrame(rows).drop(columns="tipo").to_string(index=False))
    print(f"\nEntrada: (3, {s}, {s})  ->  salida: {len(cfg['classes'])} clases (softmax)")
    print(f"Parámetros entrenables: {total:,}")
    print(f"Diagrama: {fig_path}")


if __name__ == "__main__":
    main()
