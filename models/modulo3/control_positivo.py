"""Control positivo: ¿el código detecta señal cuando SÍ la hay?

Uso:
  python models/modulo3/control_positivo.py [--set control_positivo.prob_preferencia=0.6]

En los datos reales ningún modelo supera al azar. Eso puede deberse a que los datos no tienen
señal o a un error en el código (fuga, máscara, métrica). Para distinguirlo, se generan
interacciones sintéticas CON señal conocida y se corre exactamente el mismo flujo:
  - mismos usuarios, mismo catálogo y mismo número de interacciones por usuario;
  - cada interacción es, con probabilidad p, de un destino de un tipo que el usuario prefiere
    (en los datos reales p ≈ 0,42, y el azar da 0,40);
  - dentro del tipo, el destino se elige con probabilidad proporcional a exp(beta · z(Popularity)),
    es decir, los destinos mejor calificados reciben más visitas (beta = 0 lo apaga).
Si los modelos con contenido mejoran claramente y la popularidad no, el código funciona.

Salida: outputs/control_positivo/ (datos, splits, métricas) y figures/m3_control_positivo.png
"""
from __future__ import annotations

import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common import (base_parser, cargar_datos, fig_dir, fig_name, load_config, out_dir, preferencias_a_tipos,
                    resolve, set_seed)
from evaluacion import evaluar
from modelos import IALS, Aleatorio, Codificador, ContenidoPref, DosTorres, ItemKNN, Popularidad
from particion import particionar


def generar(cfg: dict, destino: "Path") -> None:
    rng = np.random.default_rng(cfg["control_positivo"]["seed"])
    p = cfg["control_positivo"]["prob_preferencia"]
    ddir = resolve(cfg["paths"]["datos_dir"])
    usuarios = pd.read_csv(ddir / "usuarios.csv")
    destinos = pd.read_csv(ddir / "destinos.csv")
    real = pd.read_csv(ddir / "interacciones.csv")
    beta = cfg["control_positivo"]["beta_popularidad"]
    z = (destinos["Popularity"] - destinos["Popularity"].mean()) / destinos["Popularity"].std()
    destinos_w = destinos.assign(w=np.exp(beta * z))
    por_tipo = destinos.groupby("Type")["DestinationID"].apply(np.array).to_dict()
    pesos = {t: (g["w"] / g["w"].sum()).values for t, g in destinos_w.groupby("Type")}
    tipos = sorted(por_tipo)
    prefs = usuarios.set_index("UserID")["Preferences"].map(preferencias_a_tipos)
    filas = []
    for _, r in real.iterrows():
        pref = prefs[r["UserID"]]
        otros = [t for t in tipos if t not in pref]
        t = rng.choice(pref) if rng.random() < p else rng.choice(otros)
        filas.append({**r.to_dict(), "DestinationID": int(rng.choice(por_tipo[t], p=pesos[t]))})
    destino.mkdir(parents=True, exist_ok=True)
    usuarios.to_csv(destino / "usuarios.csv", index=False)
    destinos.to_csv(destino / "destinos.csv", index=False)
    pd.DataFrame(filas).to_csv(destino / "interacciones.csv", index=False)


def evaluar_flujo(cfg: dict, n_semillas: int, hp_ref: dict) -> pd.DataFrame:
    usuarios, items, inter = cargar_datos(cfg)
    sp = particionar(cfg, inter)
    cod = Codificador(usuarios, items)
    fab = {
        "Aleatorio": lambda s: Aleatorio(cod, cfg, seed=s),
        "Popularidad": lambda s: Popularidad(cod, cfg, seed=s),
        "Contenido (preferencias)": lambda s: ContenidoPref(cod, cfg, seed=s),
        "ItemKNN": lambda s: ItemKNN(cod, cfg, seed=s, **hp_ref["itemknn"]),
        "iALS": lambda s: IALS(cod, cfg, seed=s, **hp_ref["ials"]),
        "Dos torres (red neuronal)": lambda s: DosTorres(cod, cfg, seed=s),
    }
    k = cfg["eval"]["k"]
    filas = []
    for nombre, f in fab.items():
        for s in range(n_semillas):
            set_seed(s)
            m = f(s)
            m.fit(sp["train"], sp["val"]) if isinstance(m, DosTorres) else m.fit(sp["train"])
            for conj in ["test", "test_nuevos"]:
                r = evaluar(m, cfg, sp, conj)["resumen"]
                filas.append({"modelo": nombre, "semilla": s, "conjunto": conj, "ndcg": r[f"ndcg@{k}"],
                              "recall": r[f"recall@{k}"]})
    return pd.DataFrame(filas)


def main():
    p = base_parser(__doc__)
    p.add_argument("--semillas", type=int, default=10)
    args = p.parse_args()
    cfg = load_config(args)
    base_out = out_dir(cfg)
    ctrl = base_out / "control_positivo"
    # misma arquitectura que la red final, si ya se hizo la búsqueda
    mejor = base_out / "search" / "mejor_config.yaml"
    if mejor.exists():
        with open(mejor, encoding="utf-8") as f:
            mc = yaml.safe_load(f)
        cfg["model"], cfg["train"] = mc["model"], mc["train"]
        if cfg["_demo"]:
            cfg["train"]["epochs"] = cfg["demo"]["epochs"]
    hp_ref = {"itemknn": {"k_vecinos": 50, "shrink": 0}, "ials": {"factores": 16, "reg": 0.1, "alpha": 10}}
    ref = base_out / "referencia" / "resumen.json"
    if ref.exists():
        import json
        hp_ref = json.loads(ref.read_text(encoding="utf-8"))["hp"]

    n = 2 if cfg["_demo"] else args.semillas
    print(f"Datos reales ({n} semillas)...")
    real = evaluar_flujo(cfg, n, hp_ref).assign(datos="reales")
    generar(cfg, ctrl / "datos")
    c2 = copy.deepcopy(cfg)
    c2["paths"]["datos_dir"] = str(ctrl / "datos")
    c2["paths"]["out_dir"] = str(ctrl)
    print(f"Control positivo ({cfg['control_positivo']}, {n} semillas)...")
    cp = cfg["control_positivo"]
    sint = evaluar_flujo(c2, n, hp_ref).assign(datos=f"control (p={cp['prob_preferencia']}, beta={cp['beta_popularidad']})")
    df = pd.concat([real, sint])
    df.to_csv(ctrl / "resultados.csv", index=False)
    res = df.groupby(["datos", "conjunto", "modelo"], sort=False)["ndcg"].agg(["mean", "std"]).round(4)
    res.to_csv(ctrl / "resumen.csv")
    print(res.to_string())

    k = cfg["eval"]["k"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, conj, tit in [(axes[0], "test", "Usuarios conocidos"), (axes[1], "test_nuevos", "Usuarios nuevos")]:
        d = df[df["conjunto"] == conj].groupby(["modelo", "datos"], sort=False)["ndcg"].agg(["mean", "std"]).unstack()
        modelos = d.index.tolist()
        x = np.arange(len(modelos))
        for j, (col, color) in enumerate(zip(d["mean"].columns, ["#BBBBBB", "#4C72B0"])):
            ax.bar(x + (j - 0.5) * 0.38, d["mean"][col], 0.38, yerr=d["std"][col], color=color, label=col, capsize=3)
        ax.set_xticks(x, [m.replace(" (", "\n(") for m in modelos], fontsize=8)
        ax.set_title(tit)
        ax.set_ylabel(f"NDCG@{k} (prueba)")
    axes[0].legend()
    fig.suptitle("Control positivo: el mismo código con datos reales y con datos con señal conocida")
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "control_positivo.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
