"""Paso 9. Preguntas de negocio del Módulo 3.

Uso (después de semillas.py y evaluar.py):
  python models/modulo3/negocio.py [--set negocio.usuarios_por_campana=200 negocio.tasa_clic_a_viaje=0.03]

1. Usuarios nuevos: ¿qué recomendar a un cliente sin historial? Se comparan popularidad, regla por
   preferencias declaradas y la red de dos torres con id "desconocido", sobre usuarios apartados por
   completo (test_nuevos), con 30 semillas.
2. Concentración: ¿las recomendaciones se concentran en pocos destinos/lugares? Gini, HHI y reparto
   de las recomendaciones por lugar frente a la demanda real, y lo que implicaría para los cupos.
3. Campaña: si solo se promociona un lugar este mes, ¿a quién mostrarlo y cuántas conversiones esperar?

Salida: outputs/negocio/*.csv, resumen.json y figuras m3_usuarios_nuevos.png,
        m3_concentracion_lugares.png, m3_campana.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import base_parser, cargar_datos, cargar_splits, fig_dir, fig_name, load_config, out_dir, save_json
from evaluar import CLAVES, COLORES, cargar_resultados
from metricas import bootstrap_ic, enmascarar
from modelos import Codificador, DosTorres


def usuarios_nuevos(cfg, ndir):
    k = cfg["eval"]["k"]
    ps = pd.read_csv(out_dir(cfg, "semillas") / "por_semilla.csv")
    col = f"ndcg@{k}_nuevos"
    estr = ["Aleatorio", "Popularidad", "Contenido (preferencias)", "Dos torres (red neuronal)"]
    res = ps[ps["modelo"].isin(estr)].groupby("modelo")[[col, f"recall@{k}_nuevos", f"cobertura@{k}_nuevos"]] \
        .agg(["mean", "std", "min", "max"]).loc[estr]
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    fig, ax = plt.subplots(figsize=(9, 4))
    datos = [ps.loc[ps["modelo"] == e, col].values for e in estr]
    ax.boxplot(datos, tick_labels=[e.replace(" (", "\n(") for e in estr])
    ax.axhline(datos[0].mean(), color="gray", ls="--", lw=1, label="media del azar")
    ax.set(ylabel=f"NDCG@{k} (usuarios nuevos, prueba)",
           title=f"Arranque en frío: {len(ps['semilla'].unique())} semillas por estrategia")
    ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "usuarios_nuevos.png"), dpi=150); plt.close(fig)
    return res


def concentracion(cfg, items, sp, top):
    k = cfg["eval"]["k"]
    lugar = items.set_index("item")["Name"]
    demanda = sp["test"]["item"].map(lugar).value_counts(normalize=True)
    filas = []
    for c, t in top.items():
        rec = pd.Series(lugar.loc[t[:, :k].ravel()].values).value_counts(normalize=True)
        prim = pd.Series(lugar.loc[t[:, 0]].values).value_counts()
        for L in sorted(lugar.unique()):
            filas.append({"modelo": CLAVES[c], "clave": c, "lugar": L, "frac_recomendaciones": rec.get(L, 0.0),
                          "frac_demanda_real_test": demanda.get(L, 0.0), "usuarios_con_primera_rec": int(prim.get(L, 0))})
    df = pd.DataFrame(filas)
    hhi = df.groupby("modelo")["frac_recomendaciones"].apply(lambda s: float((s ** 2).sum()))
    # Capacidad: si cada usuario de prueba reservara su primera recomendación, ¿cuántos irían a cada lugar?
    cupos = cfg["negocio"]["cupos_por_lugar"]
    df["excede_cupos"] = df["usuarios_con_primera_rec"] > cupos
    piv = df.pivot(index="lugar", columns="clave", values="frac_recomendaciones")[list(CLAVES)]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    piv.T.rename(index=CLAVES).plot(kind="barh", stacked=True, ax=ax[0], colormap="tab10")
    ax[0].axvline(0.2, color="k", ls=":", lw=0.8)
    ax[0].set(title=f"Reparto de las recomendaciones top-{k} por lugar", xlabel="fracción de recomendaciones", ylabel="")
    ax[0].legend(fontsize=7, loc="lower right")
    pr = df.pivot(index="lugar", columns="clave", values="usuarios_con_primera_rec")[list(CLAVES)]
    x = np.arange(len(pr))
    w = 0.13
    for j, c in enumerate(CLAVES):
        ax[1].bar(x + (j - 2.5) * w, pr[c], w, color=COLORES[c], label=CLAVES[c])
    ax[1].axhline(cupos, color="r", ls="--", lw=1, label=f"cupos por lugar ({cupos}, supuesto)")
    ax[1].set_xticks(x, pr.index, fontsize=8)
    ax[1].set(title="Usuarios que irían a cada lugar si reservan la 1.ª recomendación", ylabel="usuarios de prueba")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "concentracion_lugares.png"), dpi=150); plt.close(fig)
    return df, hhi


def campana(cfg, items, usuarios, sp, modelo):
    """Para cada lugar L: puntaje del usuario = máximo puntaje de la red sobre los destinos de L.
    Conversión (definición operativa) = el destino de prueba del usuario pertenece a L.

    Todas las estrategias eligen dentro del MISMO grupo elegible: usuarios que no han interactuado
    con L. Sin esta restricción la red gana por un artefacto: el enmascarado de vistos le impide
    elegir a quien ya visitó L (que no puede "convertir" en prueba), mientras el azar sí los incluye."""
    neg = cfg["negocio"]
    N = neg["usuarios_por_campana"]
    us = np.sort(sp["test"]["UserID"].unique())
    s = enmascarar(modelo.puntajes(us), us, pd.concat([sp["train"], sp["val"]]))
    lugar_item = items["Name"].values
    real = sp["test"].groupby("UserID")["item"].apply(lambda x: set(lugar_item[list(x)])).reindex(us)
    prefs = usuarios.set_index("UserID").loc[us, "Preferences"].values
    hist = pd.concat([sp["train"], sp["val"]])
    hist = hist.assign(lugar=lugar_item[hist["item"].values],
                       pref=hist["UserID"].map(usuarios.set_index("UserID")["Preferences"]))
    rng = np.random.default_rng(cfg["seed"])
    filas = []
    for L in sorted(set(lugar_item)):
        conv = np.array([L in r for r in real])
        ya = set(hist.loc[hist["lugar"] == L, "UserID"])
        eleg = np.array([u not in ya for u in us])
        score = np.where(np.isin(lugar_item, [L])[None, :], s, -np.inf).max(axis=1)
        score = np.where(eleg, score, -np.inf)
        tasa_seg = hist.groupby("pref")["lugar"].apply(lambda x: (x == L).mean())
        seg = tasa_seg.idxmax()
        grupos = {
            "red (top-N por puntaje)": np.argsort(-score)[:min(N, eleg.sum())],
            f"segmento '{seg}'": rng.permutation(np.where((prefs == seg) & eleg)[0])[:N],
            "al azar": rng.permutation(np.where(eleg)[0])[:N],
        }
        for g, idx in grupos.items():
            lo, hi = bootstrap_ic(conv[idx].astype(float), cfg["eval"]["n_bootstrap"], cfg["seed"])
            filas.append({"lugar": L, "estrategia": g, "usuarios_mostrados": len(idx),
                          "tasa_conversion": conv[idx].mean(), "ic_lo": lo, "ic_hi": hi,
                          "conversiones_esperadas": conv[idx].mean() * len(idx),
                          "viajes_esperados": conv[idx].mean() * len(idx) * neg["tasa_clic_a_viaje"],
                          "usuarios_elegibles": int(eleg.sum()), "tasa_base_elegibles": conv[eleg].mean()})
    df = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    est = df["estrategia"].str.replace(r"segmento '.*'", "segmento con más afinidad histórica", regex=True)
    df["estrategia_tipo"] = est
    tipos = list(dict.fromkeys(est))
    lugares = sorted(df["lugar"].unique())
    x = np.arange(len(lugares))
    for j, t in enumerate(tipos):
        d = df[df["estrategia_tipo"] == t].set_index("lugar").loc[lugares]
        ax.bar(x + (j - 1) * 0.27, d["tasa_conversion"], 0.27, yerr=[d["tasa_conversion"] - d["ic_lo"],
               d["ic_hi"] - d["tasa_conversion"]], capsize=3, label=t)
    ax.set_xticks(x, lugares)
    ax.set(ylabel="tasa de conversión (prueba)", title=f"Campaña de un solo lugar: a quién mostrarla (N={N}, IC 95 %)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "campana.png"), dpi=150); plt.close(fig)
    return df


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    usuarios, items, _ = cargar_datos(cfg)
    sp = cargar_splits(cfg)
    cod = Codificador(usuarios, items)
    ndir = out_dir(cfg, "runs", "dos_torres")
    modelo = DosTorres.cargar(ndir / "modelo.pt", cod, cfg)
    nd = out_dir(cfg, "negocio")

    nuevos = usuarios_nuevos(cfg, ndir)
    nuevos.to_csv(nd / "usuarios_nuevos.csv")
    _, top = cargar_resultados(cfg)
    conc, hhi = concentracion(cfg, items, sp, top)
    conc.to_csv(nd / "concentracion_lugares.csv", index=False)
    camp = campana(cfg, items, usuarios, sp, modelo)
    camp.to_csv(nd / "campana.csv", index=False)
    save_json({"hhi_lugares_por_modelo": hhi.to_dict(), "supuestos": cfg["negocio"]}, nd / "resumen.json")

    with pd.option_context("display.width", 220, "display.precision", 4):
        print("== Usuarios nuevos\n", nuevos.iloc[:, :4])
        print("== HHI del reparto por lugar (0,2 = uniforme entre 5 lugares)\n", hhi)
        print("== Campaña\n", camp[["lugar", "estrategia", "tasa_conversion", "ic_lo", "ic_hi",
                                    "conversiones_esperadas", "viajes_esperados"]].to_string(index=False))


if __name__ == "__main__":
    main()
