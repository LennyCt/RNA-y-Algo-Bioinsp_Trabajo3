"""Paso 8. Evaluación en prueba y figuras del Módulo 3.

Uso (después de referencia.py y train.py):
  python models/modulo3/evaluar.py [--set eval.k=5]

Produce en outputs/figures/:
  m3_metricas_vs_k.png         Precision, Recall y NDCG en función de K para cada modelo
  m3_cobertura_concentracion.png cobertura del catálogo y concentración según popularidad
  m3_pocas_muchas.png          desempeño para usuarios con pocas y muchas interacciones (IC 95 %)
  m3_curvas_aprendizaje.png    pérdida de entrenamiento/validación y NDCG de validación por época
  m3_arquitectura.png          diagrama de la red de dos torres con parámetros por capa
  m3_embeddings.png            proyección 2D (t-SNE y UMAP) de los embeddings de los destinos
y en outputs/evaluacion/: tabla_test.csv, usuarios_ejemplo.csv, arquitectura.csv, embeddings_*.json
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (TIPOS, base_parser, cargar_datos, cargar_splits, fig_dir, fig_name, load_config, out_dir,
                    save_json)
from metricas import bootstrap_ic, gini
from modelos import Codificador, DosTorres

CLAVES = {"aleatorio": "Aleatorio", "popularidad": "Popularidad", "contenido": "Contenido (preferencias)",
          "itemknn": "ItemKNN", "ials": "iALS", "dos_torres": "Dos torres (red neuronal)"}
COLORES = {"aleatorio": "#999999", "popularidad": "#DD8452", "contenido": "#937860", "itemknn": "#55A868",
           "ials": "#8172B3", "dos_torres": "#4C72B0"}


def cargar_resultados(cfg, suf=""):
    rdir, ndir = out_dir(cfg, "referencia"), out_dir(cfg, "runs", "dos_torres")
    pu, top = {}, {}
    for c in CLAVES:
        if c == "dos_torres":
            pu[c] = pd.read_csv(ndir / f"por_usuario{suf}.csv")
            top[c] = np.load(ndir / f"top{suf}.npy")
        else:
            pu[c] = pd.read_csv(rdir / f"por_usuario_{c}{suf}.csv")
            top[c] = np.load(rdir / f"top_{c}{suf}.npy")
    return pu, top


def fig_metricas_k(cfg, pu):
    ks = [k for k in sorted(cfg["eval"]["k_lista"]) if f"ndcg@{k}" in pu["aleatorio"].columns]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, met in enumerate(["precision", "recall", "ndcg"]):
        for c, d in pu.items():
            ax[i].plot(ks, [d[f"{met}@{k}"].mean() for k in ks], "o-", color=COLORES[c], label=CLAVES[c],
                       lw=2.5 if c == "dos_torres" else 1.2)
        ax[i].set(title=f"{met.capitalize()}@K (prueba)", xlabel="K", xscale="log")
        ax[i].set_xticks(ks, [str(k) for k in ks])
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "metricas_vs_k.png"), dpi=150); plt.close(fig)


def fig_cobertura(cfg, top, pop_train, n_items):
    ks = [k for k in sorted(cfg["eval"]["k_lista"]) if k <= top["aleatorio"].shape[1]]
    k = cfg["eval"]["k"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    orden = np.argsort(-pop_train, kind="stable")           # destinos de más a menos populares (entrenamiento)
    for c, t in top.items():
        lw = 2.5 if c == "dos_torres" else 1.2
        ax[0].plot(ks, [len(np.unique(t[:, :kk])) / n_items for kk in ks], "o-", color=COLORES[c], label=CLAVES[c], lw=lw)
        expo = np.bincount(t[:, :k].ravel(), minlength=n_items)
        ax[1].plot(np.arange(1, n_items + 1), np.cumsum(expo[orden]) / expo.sum(), color=COLORES[c], lw=lw)
        x = np.sort(expo)
        ax[2].plot(np.linspace(0, 1, n_items + 1), np.concatenate([[0], np.cumsum(x) / x.sum()]), color=COLORES[c],
                   lw=lw, label=f"{CLAVES[c]} (Gini={gini(expo):.2f})")
    ax[0].set(title="Cobertura del catálogo", xlabel="K", ylabel="fracción de destinos recomendados", xscale="log")
    ax[0].set_xticks(ks, [str(kk) for kk in ks]); ax[0].legend(fontsize=7)
    ax[1].set(title=f"Exposición acumulada @{k} vs. popularidad", xlabel="destinos ordenados por popularidad (train)",
              ylabel="fracción acumulada de recomendaciones", xscale="log")
    ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[2].set(title=f"Curva de Lorenz de exposiciones @{k}", xlabel="fracción de destinos",
              ylabel="fracción de recomendaciones")
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "cobertura_concentracion.png"), dpi=150)
    plt.close(fig)


def fig_pocas_muchas(cfg, pu):
    k = cfg["eval"]["k"]
    filas = []
    for c, d in pu.items():
        for g in ["pocas", "muchas"]:
            v = d.loc[d["grupo"] == g, f"ndcg@{k}"].values
            lo, hi = bootstrap_ic(v, cfg["eval"]["n_bootstrap"], cfg["seed"])
            filas.append({"modelo": CLAVES[c], "clave": c, "grupo": g, "n": len(v), "ndcg": v.mean(), "lo": lo, "hi": hi})
    df = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(CLAVES))
    for j, (g, color) in enumerate([("pocas", "#BBBBBB"), ("muchas", "#4C72B0")]):
        d = df[df["grupo"] == g].set_index("clave").loc[list(CLAVES)]
        ax.bar(x + (j - 0.5) * 0.38, d["ndcg"], 0.38, color=color,
               yerr=[d["ndcg"] - d["lo"], d["hi"] - d["ndcg"]], capsize=3,
               label=f"{g} interacciones (n={int(d['n'].iloc[0])})")
    ax.set_xticks(x, [CLAVES[c].replace(" (", "\n(") for c in CLAVES], fontsize=8)
    ax.set(ylabel=f"NDCG@{k} (prueba)", title=f"Desempeño por actividad del usuario (IC 95 % bootstrap)")
    ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "pocas_muchas.png"), dpi=150); plt.close(fig)
    return df


def fig_curvas(cfg, hist: pd.DataFrame, mejor_epoca):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["epoca"], hist["loss_train"], "o-", label="entrenamiento")
    ax[0].plot(hist["epoca"], hist["loss_val"], "o-", label="validación")
    ax[1].plot(hist["epoca"], hist["ndcg_val"], "o-", color="#55A868")
    for a in ax:
        a.axvline(mejor_epoca, color="r", ls="--", lw=1, label=f"parada temprana (época {mejor_epoca})")
        a.set_xlabel("época")
    ax[0].set(title="Pérdida por época", ylabel=f"pérdida ({cfg['train']['loss']})"); ax[0].legend()
    ax[1].set(title=f"NDCG@{cfg['eval']['k']} de validación", ylabel="NDCG"); ax[1].legend()
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "curvas_aprendizaje.png"), dpi=150); plt.close(fig)


def tabla_arquitectura(modelo: DosTorres) -> pd.DataFrame:
    filas = []
    for nombre, mod in modelo.red.named_modules():
        if nombre and not list(mod.children()):
            n = sum(p.numel() for p in mod.parameters())
            forma = ""
            if hasattr(mod, "in_features"):
                forma = f"{mod.in_features} -> {mod.out_features}"
            elif hasattr(mod, "num_embeddings"):
                forma = f"{mod.num_embeddings} ids -> {mod.embedding_dim}"
            filas.append({"capa": nombre, "tipo": type(mod).__name__, "dimensiones": forma, "parametros": n})
    return pd.DataFrame(filas)


def fig_arquitectura(cfg, modelo: DosTorres, d_u, d_i):
    tab = tabla_arquitectura(modelo)
    mc = modelo.cfg["model"]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.axis("off")

    def caja(x, y, txt, color, w=3.6, h=0.55):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=color, ec="k", lw=0.8))
        ax.text(x, y, txt, ha="center", va="center", fontsize=8)

    def torre(x, nombre, n_ids, d_feat, emb, desc, pre):
        y = 6.0
        caja(x - 1.0, y, f"id {nombre}\n({n_ids:,} ids)", "#FDE9D9", w=1.8)
        caja(x + 1.1, y, f"contenido ({d_feat})\n{desc}", "#E2EFDA", w=2.3)
        y -= 0.9
        caja(x - 1.0, y, f"Embedding\n{n_ids:,} x {emb}", "#FCE4D6", w=1.8)
        ax.annotate("", (x - 1.0, y + 0.3), (x - 1.0, y + 0.62), arrowprops=dict(arrowstyle="->"))
        y -= 0.9
        caja(x, y, f"Concatenar  [{emb + d_feat}]", "#F2F2F2")
        d = emb + d_feat
        for h in mc["hidden"]:
            y -= 0.8
            caja(x, y, f"Lineal {d} -> {h} + ReLU + Dropout({mc['dropout']})", "#DDEBF7")
            d = h
        y -= 0.8
        caja(x, y, f"Lineal {d} -> {mc['out_dim']}   (vector {pre})", "#BDD7EE")
        return y

    p_u = tab[tab["capa"].str.contains("_u")]["parametros"].sum()
    p_i = tab[tab["capa"].str.contains("_i")]["parametros"].sum()
    yu = torre(3, "usuario", modelo.n_users, d_u, mc["emb_dim"], "preferencias, género,\nadultos, niños", "e_u")
    yi = torre(9, "destino", modelo.n_items, d_i, mc["emb_dim"], "tipo, estado, temporada,\nPopularity", "e_i")
    y = min(yu, yi) - 1.0
    caja(6, y, f"puntaje s(u,i) = e_u · e_i     ->  pérdida {modelo.cfg['train']['loss']}", "#FFF2CC", w=5.5)
    ax.text(3, 6.75, f"Torre de usuario ({p_u:,} parámetros)", ha="center", fontweight="bold")
    ax.text(9, 6.75, f"Torre de destino ({p_i:,} parámetros)", ha="center", fontweight="bold")
    ax.text(6, y - 0.7, f"Total entrenables: {modelo.n_parametros:,}   ·   id 0 = usuario desconocido "
                        f"(arranque en frío, p={mc['p_id_desconocido']})", ha="center", fontsize=9)
    ax.set_xlim(0, 12); ax.set_ylim(y - 1.1, 7.1)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "arquitectura.png"), dpi=150); plt.close(fig)
    return tab


def fig_embeddings(cfg, modelo: DosTorres, items: pd.DataFrame):
    from sklearn.manifold import TSNE
    proy = {}
    Z = modelo.embeddings_items()                                   # salida de la torre de destino
    proy["t-SNE · salida de la torre"] = TSNE(2, random_state=cfg["seed"], perplexity=30).fit_transform(Z)
    try:
        import umap
        proy["UMAP · salida de la torre"] = umap.UMAP(random_state=cfg["seed"]).fit_transform(Z)
    except Exception as e:  # noqa: BLE001
        print("UMAP no disponible:", e)
    if modelo.red.usar_ids:
        E = modelo.red.emb_i.weight.detach().numpy()                # solo el embedding de id
        proy["t-SNE · solo embedding de id"] = TSNE(2, random_state=cfg["seed"], perplexity=30).fit_transform(E)
    # ¿se agrupan por tipo? silueta con la etiqueta Type
    from sklearn.metrics import silhouette_score
    sil = {k: float(silhouette_score(v, items["Type"])) for k, v in proy.items()} if len(items) > 5 else {}
    fig, ax = plt.subplots(1, len(proy), figsize=(5.2 * len(proy), 4.6))
    ax = np.atleast_1d(ax)
    colores = dict(zip(TIPOS, ["#C44E52", "#4C72B0", "#8172B3", "#DD8452", "#55A868"]))
    for a, (nombre, P) in zip(ax, proy.items()):
        for t in TIPOS:
            m = items["Type"].values == t
            a.scatter(P[m, 0], P[m, 1], s=8, alpha=0.7, c=colores[t], label=t)
        a.set_title(f"{nombre}\n(silueta por tipo = {sil.get(nombre, float('nan')):.2f})", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    ax[0].legend(fontsize=8, markerscale=2)
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "embeddings.png"), dpi=150); plt.close(fig)
    # ¿la popularidad ordena algún eje?
    rho = {k: float(max(abs(np.corrcoef(v[:, j], items["Popularity"])[0, 1]) for j in range(2)))
           for k, v in proy.items()}
    return {"silueta_por_tipo": sil, "max_corr_eje_popularidad": rho}


def usuarios_ejemplo(cfg, sp, pu_nn, top_nn, top_pop, usuarios_test, items, usuarios, n=5):
    """5 usuarios de perfiles distintos: uno por grupo de preferencias + el más activo + uno con 1 interacción."""
    k = cfg["eval"]["k"]
    prefs = usuarios.set_index("UserID")
    n_tr = sp["train"].groupby("UserID").size()
    candidatos = pu_nn.assign(pref=pu_nn["UserID"].map(prefs["Preferences"]))
    elegidos = []
    for pref in sorted(candidatos["pref"].unique()):
        d = candidatos[(candidatos["pref"] == pref) & ~candidatos["UserID"].isin(elegidos)]
        d = d.sort_values(["n_train", "UserID"], ascending=[False, True])
        elegidos.append(int(d.iloc[0]["UserID"]))
    resto = candidatos[~candidatos["UserID"].isin(elegidos)]
    elegidos.append(int(resto.loc[resto[f"hit@{k}"].idxmax(), "UserID"]) if resto[f"hit@{k}"].max() > 0
                    else int(resto.iloc[0]["UserID"]))
    resto = candidatos[~candidatos["UserID"].isin(elegidos) & (candidatos["n_train"] == 1)]
    elegidos.append(int(resto.iloc[0]["UserID"]))
    elegidos = elegidos[:n]
    pos = {u: i for i, u in enumerate(usuarios_test)}
    it = items.set_index("item")
    desc = lambda i: f"{it.loc[i, 'Name']} [{it.loc[i, 'Type']}] (id {it.loc[i, 'item_key']}, pop {it.loc[i, 'Popularity']:.1f})"  # noqa: E731
    filas = []
    for u in elegidos:
        hist = sp["train"][sp["train"]["UserID"] == u]
        prueba = sp["test"][sp["test"]["UserID"] == u]["item"].tolist()
        recs = top_nn[pos[u], :k]
        tipos_rec = it.loc[recs, "Type"]
        tipos_pref = prefs.loc[u, "Preferences"]
        coinc = np.mean([t in [x.strip().replace("Beaches", "Beach") for x in tipos_pref.split(",")] for t in tipos_rec])
        filas.append({
            "UserID": u, "preferencias": tipos_pref, "genero": prefs.loc[u, "Gender"],
            "adultos": int(prefs.loc[u, "NumberOfAdults"]), "ninos": int(prefs.loc[u, "NumberOfChildren"]),
            "historial_train": "; ".join(f"{desc(i)} calif. {r:.0f}" for i, r in zip(hist["item"], hist["rating"])),
            "destino_prueba": "; ".join(desc(i) for i in prueba),
            f"top{k}_red": "; ".join(desc(i) for i in recs),
            "acierto_red": bool(set(recs) & set(prueba)),
            "frac_recs_tipo_preferido": float(coinc),
            f"top5_popularidad": "; ".join(desc(i) for i in top_pop[pos[u], :5]),
        })
    return pd.DataFrame(filas)


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    usuarios, items, _ = cargar_datos(cfg)
    sp = cargar_splits(cfg)
    cod = Codificador(usuarios, items)
    edir = out_dir(cfg, "evaluacion")
    k = cfg["eval"]["k"]
    ndir = out_dir(cfg, "runs", "dos_torres")
    modelo = DosTorres.cargar(ndir / "modelo.pt", cod, cfg)
    cfg_modelo = {**cfg, "model": modelo.cfg["model"]}
    import yaml
    with open(ndir / "config.yaml", encoding="utf-8") as f:
        cfg_run = yaml.safe_load(f)
    modelo.cfg["train"] = cfg_run["train"]

    pu, top = cargar_resultados(cfg)
    pop_train = np.bincount(sp["train"]["item"], minlength=len(items)).astype(float)
    fig_metricas_k(cfg, pu)
    fig_cobertura(cfg, top, pop_train, len(items))
    pm = fig_pocas_muchas(cfg, pu)
    pm.to_csv(edir / "pocas_muchas.csv", index=False)
    hist = pd.read_csv(ndir / "historia.csv")
    mejor_ep = int(hist.loc[hist["loss_val"].idxmin(), "epoca"]) if cfg_run["train"].get("criterio_parada", "loss") == "loss" \
        else int(hist.loc[hist["ndcg_val"].idxmax(), "epoca"])
    fig_curvas(cfg_run | {"eval": cfg["eval"]}, hist, mejor_ep)
    d_u, d_i = modelo.Xu_all.shape[1], modelo.Xi.shape[1]
    arq = fig_arquitectura(cfg, modelo, d_u, d_i)
    arq.to_csv(edir / "arquitectura.csv", index=False)
    emb = fig_embeddings(cfg, modelo, items) if len(items) > 20 else {}
    save_json(emb, edir / "embeddings_resumen.json")

    # tabla de prueba con IC bootstrap
    filas = []
    for c, d in pu.items():
        fila = {"modelo": CLAVES[c]}
        for met in ["precision", "recall", "ndcg"]:
            v = d[f"{met}@{k}"].values
            lo, hi = bootstrap_ic(v, cfg["eval"]["n_bootstrap"], cfg["seed"])
            fila.update({f"{met}@{k}": v.mean(), f"{met}@{k}_ic": f"[{lo:.4f}, {hi:.4f}]"})
        expo = np.bincount(top[c][:, :k].ravel(), minlength=len(items))
        fila.update({f"cobertura@{k}": float((expo > 0).mean()), f"gini@{k}": gini(expo)})
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    # nivel de azar teórico: K / número de candidatos no vistos
    n_cand = len(items) - pu["aleatorio"]["n_train"].values - 1
    tabla.attrs["azar"] = float(np.mean(np.minimum(k / n_cand, 1)))
    tabla.to_csv(edir / "tabla_test.csv", index=False)
    save_json({"recall_azar_teorico": tabla.attrs["azar"]}, edir / "azar.json")

    pu_nn = pu["dos_torres"]
    ej = usuarios_ejemplo(cfg, sp, pu_nn, top["dos_torres"], top["popularidad"],
                          np.load(out_dir(cfg, "referencia") / "usuarios.npy"), items, usuarios)
    ej.to_csv(edir / "usuarios_ejemplo.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_colwidth", 60, "display.precision", 4):
        print(tabla.to_string(index=False))
        print(f"Recall@{k} esperado al azar: {tabla.attrs['azar']:.4f}")
        print(pm.to_string(index=False))
        print(arq.to_string(index=False))
        print("Embeddings:", emb)
        print(ej[["UserID", "preferencias", "acierto_red", "frac_recs_tipo_preferido"]].to_string(index=False))


if __name__ == "__main__":
    main()
