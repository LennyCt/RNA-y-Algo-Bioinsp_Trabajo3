"""Diagrama de la arquitectura de las redes finales del módulo 1 (MLP y secuencial).

Uso (desde la raíz, después de train.py):
  python models/modulo1/arquitectura.py            # las dos redes guardadas
  python models/modulo1/arquitectura.py --run mlp

Lee outputs/runs/<run>/modelo.pt (no reentrena) y produce:
  outputs/figures/m1_arquitectura_<run>.png   capas, dimensiones, activaciones y parámetros
  outputs/arquitectura_<run>.csv              tabla capa por capa
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import base_parser, load_config, out_dir
from inferencia import cargar_modelo


def tabla(modelo) -> pd.DataFrame:
    filas = []
    for nombre, mod in modelo.named_modules():
        if not nombre or list(mod.children()):
            continue
        n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        if hasattr(mod, "in_features"):
            dims = f"{mod.in_features} → {mod.out_features}"
        elif hasattr(mod, "num_embeddings"):
            dims = f"{mod.num_embeddings} rutas → {mod.embedding_dim}"
        elif hasattr(mod, "hidden_size"):
            dims = f"{mod.input_size} → {mod.hidden_size} ({mod.num_layers} capa)"
        else:
            dims = ""
        filas.append({"capa": nombre, "tipo": type(mod).__name__, "dimensiones": dims, "parametros": n})
    return pd.DataFrame(filas)


def dibujar(run: str, ck: dict, modelo, tab: pd.DataFrame, path):
    L, H = ck["L"], ck["H"]
    k = len(ck["cal_nombres"])
    total = int(tab["parametros"].sum())
    fig, ax = plt.subplots(figsize=(11, 6.8))
    ax.axis("off")

    def caja(x, y, txt, color, w=4.2, h=0.6):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=color, ec="k", lw=0.8))
        ax.text(x, y, txt, ha="center", va="center", fontsize=8.5)

    def flecha(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9))

    y = 7.0
    caja(1.7, y, f"historia de pasajeros\n{L} días (escalada)", "#E2EFDA", w=2.8)
    caja(5.0, y, f"calendario futuro\n{H} días × {k} variables", "#E2EFDA", w=2.8)
    caja(8.3, y, "id de la ruta", "#FDE9D9", w=2.8)
    p = dict(zip(tab["capa"], tab["parametros"]))
    caja(8.3, y - 1.0, f"Embedding 6 → {modelo.emb.embedding_dim}\n({p.get('emb', 0)} parámetros)", "#FCE4D6", w=2.8)
    flecha(8.3, y - 0.3, 8.3, y - 0.7)
    if run == "seq":
        enc = modelo.enc
        caja(1.7, y - 1.0, f"{type(enc).__name__} {enc.input_size} → {enc.hidden_size}\n"
                           f"(historia + calendario pasado;\n{p.get("enc", 0):,} parámetros)", "#DDEBF7", w=2.8)
        flecha(1.7, y - 0.3, 1.7, y - 0.7)
        d_in = enc.hidden_size + H * k + modelo.emb.embedding_dim
        cuerpo = modelo.cabeza
        nombre_cuerpo = "cabeza"
    else:
        d_in = L + H * k + modelo.emb.embedding_dim
        cuerpo = modelo.cuerpo
        nombre_cuerpo = "cuerpo"
    yc = y - 2.2
    caja(5.0, yc, f"Concatenar  [{d_in}]", "#F2F2F2", w=4.6)
    for x0 in (1.7, 5.0, 8.3):
        flecha(x0, (y - 1.3) if x0 != 5.0 else (y - 0.3), 5.0, yc + 0.3)
    yy = yc
    capas = list(cuerpo)
    i = 0
    while i < len(capas):
        lin = capas[i]
        act = type(capas[i + 1]).__name__ if i + 1 < len(capas) else ""
        drop = capas[i + 2].p if i + 2 < len(capas) and hasattr(capas[i + 2], "p") else None
        yy -= 0.95
        n = sum(q.numel() for q in lin.parameters())
        caja(5.0, yy, f"Lineal {lin.in_features} → {lin.out_features} + {act}"
                      + (f" + Dropout({drop})" if drop else "") + f"\n({n:,} parámetros)", "#DDEBF7", w=4.6)
        flecha(5.0, yy + 0.65, 5.0, yy + 0.3)
        i += 3
    yy -= 0.95
    sal = modelo.salida.lin
    caja(5.0, yy, f"Lineal {sal.in_features} → {sal.out_features} = 2 × {H} horizontes\n"
                  f"({sum(q.numel() for q in sal.parameters()):,} parámetros)", "#BDD7EE", w=4.6)
    flecha(5.0, yy + 0.65, 5.0, yy + 0.3)
    yy -= 1.05
    caja(5.0, yy, "media  μ_h = s · exp(o₁,h)        P90  q_h = μ_h + s · softplus(o₂,h)",
         "#FFF2CC", w=7.0)
    flecha(5.0, yy + 0.7, 5.0, yy + 0.3)
    nombre = {"mlp": "MLP global", "seq": f"Red secuencial ({type(getattr(modelo, 'enc', None)).__name__}) global"}[run]
    ax.text(5.0, 7.75, f"{nombre}: {total:,} parámetros entrenables", ha="center", fontsize=11, fontweight="bold")
    ax.text(5.0, yy - 0.65, "s = escala de la ruta (media de entrenamiento). Pérdida: puntual (media) + pinball "
                            "(cuantil 0,9).", ha="center", fontsize=8)
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(yy - 1.0, 8.1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return total


def main():
    p = base_parser(__doc__)
    p.add_argument("--run", choices=["mlp", "seq"], nargs="*", default=["mlp", "seq"])
    args = p.parse_args()
    cfg = load_config(args)
    for run in args.run:
        m = cargar_modelo(run, cfg)
        modelo = m["modelos"][0]
        tab = tabla(modelo)
        tab.to_csv(out_dir(cfg) / f"arquitectura_{run}.csv", index=False)
        total = dibujar(run, m["ck"], modelo, tab, out_dir(cfg, "figures") / f"m1_arquitectura_{run}.png")
        print(f"{run}: {total:,} parámetros entrenables")
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
