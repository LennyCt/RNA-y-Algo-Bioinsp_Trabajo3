"""Paso 2. Análisis descriptivo y pruebas de hipótesis sobre qué explica las preferencias.

Uso:
  python models/modulo3/descriptivo.py

Produce:
  outputs/figures/m3_cola_larga.png          interacciones por usuario y por destino, curva de Lorenz
  outputs/figures/m3_preferencias_vs_tipo.png preferencias declaradas vs. tipo de destino visitado
  outputs/figures/m3_calificaciones.png      calificación por tipo, por coincidencia con la preferencia
  outputs/descriptivo/hipotesis.json         cada hipótesis con su prueba, estadístico y valor p
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import TIPOS, base_parser, cargar_datos, fig_dir, fig_name, load_config, out_dir, resolve, save_json


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def lorenz(x):
    x = np.sort(np.asarray(x, dtype=float))
    y = np.concatenate([[0], np.cumsum(x) / x.sum()])
    return np.linspace(0, 1, len(y)), y


def consistencia_tipo(inter_tipo: pd.DataFrame, n_perm: int, rng) -> dict:
    """¿Los destinos de un mismo usuario son del mismo tipo más de lo que daría el azar?
    Estadístico: fracción de pares (dentro de cada usuario) con el mismo tipo. Prueba de permutación
    barajando el tipo entre todas las interacciones (conserva cuántas tiene cada usuario)."""
    n_por_u = inter_tipo.groupby("UserID").size()
    x = inter_tipo[inter_tipo["UserID"].isin(n_por_u[n_por_u >= 2].index)].sort_values("UserID")
    u_idx = pd.factorize(x["UserID"])[0]
    t_idx = pd.factorize(x["Type"])[0]
    n_u, n_t = u_idx.max() + 1, t_idx.max() + 1
    largos = np.bincount(u_idx)
    total = (largos * (largos - 1) / 2).sum()

    def stat(t):
        cnt = np.bincount(u_idx * n_t + t, minlength=n_u * n_t)
        return (cnt * (cnt - 1) / 2).sum() / total

    obs = stat(t_idx)
    perm = np.array([stat(rng.permutation(t_idx)) for _ in range(n_perm)])
    return {"usuarios_con_2_o_mas": int(n_u), "frac_pares_mismo_tipo": float(obs),
            "esperado_azar": float(perm.mean()), "p_valor_permutacion": float((perm >= obs).mean())}


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    rng = np.random.default_rng(cfg["seed"])
    usuarios, items, inter = cargar_datos(cfg)
    crudo = pd.read_csv(resolve(cfg["paths"]["datos_dir"]) / "interacciones.csv")
    fdir, odir = fig_dir(cfg), out_dir(cfg, "descriptivo")

    # ------------------------------------------------ distribución de interacciones (cola larga)
    por_usuario = inter.groupby("UserID").size().reindex(usuarios["UserID"], fill_value=0)
    por_item = inter.groupby("item").size().reindex(items["item"], fill_value=0)
    pop_sorted = np.sort(por_item.values)[::-1]
    top10 = pop_sorted[: max(1, len(pop_sorted) // 10)].sum() / pop_sorted.sum()
    resumen = {
        "usuarios": int(len(usuarios)), "items": int(len(items)), "interacciones": int(len(inter)),
        "densidad": float(len(inter) / (len(usuarios) * len(items))),
        "usuarios_sin_interacciones": int((por_usuario == 0).sum()),
        "items_sin_interacciones": int((por_item == 0).sum()),
        "interacciones_por_usuario": {str(k): int(v) for k, v in por_usuario.value_counts().sort_index().items()},
        "interacciones_por_item": {str(k): int(v) for k, v in por_item.value_counts().sort_index().items()},
        "frac_usuarios_con_1_o_2": float(((por_usuario >= 1) & (por_usuario <= 2)).sum() / (por_usuario >= 1).sum()),
        "frac_interacciones_top10pct_items": float(top10),
        "gini_items": gini(por_item.values),
        "gini_usuarios": gini(por_usuario[por_usuario > 0].values),
    }

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    vc = por_usuario[por_usuario > 0].value_counts().sort_index()
    ax[0].bar(vc.index, vc.values, color="#4C72B0")
    ax[0].set(title="Interacciones por usuario", xlabel="n.º de destinos con interacción", ylabel="usuarios")
    vc = por_item.value_counts().sort_index()
    ax[1].bar(vc.index, vc.values, color="#DD8452")
    ax[1].set(title="Interacciones por destino", xlabel="n.º de usuarios con interacción", ylabel="destinos")
    ax[2].plot(np.arange(1, len(pop_sorted) + 1), pop_sorted, color="#DD8452", label="destinos (ordenados)")
    ax[2].set(title="Cola larga de destinos", xlabel="rango del destino", ylabel="interacciones")
    ins = ax[2].inset_axes([0.45, 0.4, 0.5, 0.5])
    x, y = lorenz(por_item.values)
    ins.plot(x, y, color="#DD8452"); ins.plot([0, 1], [0, 1], "k--", lw=0.8)
    ins.set_title(f"Lorenz (Gini={resumen['gini_items']:.2f})", fontsize=8); ins.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(fdir / fig_name(cfg, "cola_larga.png"), dpi=150); plt.close(fig)

    # ------------------------------------------------ hipótesis sobre las preferencias
    m = inter.merge(items[["item", "Type", "Name", "Popularity"]], on="item").merge(usuarios, on="UserID")
    m["coincide"] = [t in s for t, s in zip(m["Type"], m["tipos_pref"])]
    hip = []

    # H1: los usuarios eligen destinos del tipo que declaran preferir
    tab = pd.crosstab(m["Preferences"], m["Type"]).reindex(columns=TIPOS, fill_value=0)
    chi2, p, dof, esperado = stats.chi2_contingency(tab)
    p_esp = float(np.mean([items["Type"].isin(s).mean() for s in m["tipos_pref"]]))
    bt = stats.binomtest(int(m["coincide"].sum()), len(m), p_esp, alternative="greater")
    cramer = float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))
    hip.append({"id": "H1", "hipotesis": "Los usuarios interactúan con destinos del tipo que declaran preferir",
                "prueba": "chi-cuadrado de independencia Preferences x Type; binomial de la tasa de coincidencia",
                "chi2": float(chi2), "gl": int(dof), "p_chi2": float(p), "V_cramer": cramer,
                "tasa_coincidencia": float(m["coincide"].mean()), "tasa_esperada_azar": p_esp,
                "p_binomial": float(bt.pvalue),
                "confirmada": bool(p < 0.05 and bt.pvalue < 0.05)})

    # H2: la calificación es mayor cuando el destino coincide con la preferencia
    a, b = m.loc[m["coincide"], "rating"], m.loc[~m["coincide"], "rating"]
    mw = stats.mannwhitneyu(a, b, alternative="greater")
    hip.append({"id": "H2", "hipotesis": "La calificación es mayor si el destino coincide con la preferencia",
                "prueba": "Mann-Whitney U (unilateral)", "media_coincide": float(a.mean()),
                "media_no_coincide": float(b.mean()), "p": float(mw.pvalue), "confirmada": bool(mw.pvalue < 0.05)})

    # H3: los destinos con mayor atributo Popularity reciben más interacciones
    pop_attr = items.set_index("item")["Popularity"]
    rho, p3 = stats.spearmanr(pop_attr.loc[por_item.index], por_item.values)
    hip.append({"id": "H3", "hipotesis": "Los destinos con mayor 'Popularity' reciben más interacciones",
                "prueba": "correlación de Spearman", "rho": float(rho), "p": float(p3), "confirmada": bool(p3 < 0.05 and rho > 0)})

    # H4: los destinos con mayor Popularity reciben mejores calificaciones
    rho4, p4 = stats.spearmanr(m["Popularity"], m["rating"])
    hip.append({"id": "H4", "hipotesis": "Los destinos con mayor 'Popularity' reciben mejores calificaciones",
                "prueba": "correlación de Spearman", "rho": float(rho4), "p": float(p4), "confirmada": bool(p4 < 0.05 and rho4 > 0)})

    # H5: la calificación depende del tipo de destino / del perfil (género, niños)
    for hid, col, txt in [("H5a", "Type", "tipo de destino"), ("H5b", "Gender", "género"),
                          ("H5c", "NumberOfChildren", "número de niños")]:
        grupos = [g["rating"].values for _, g in m.groupby(col)]
        kw = stats.kruskal(*grupos)
        hip.append({"id": hid, "hipotesis": f"La calificación depende del {txt}", "prueba": "Kruskal-Wallis",
                    "H": float(kw.statistic), "p": float(kw.pvalue),
                    "medias": {str(k): float(v) for k, v in m.groupby(col)["rating"].mean().items()},
                    "confirmada": bool(kw.pvalue < 0.05)})

    # H6: cada usuario es consistente en el tipo de destino (la base del filtrado colaborativo)
    # Se calcula sobre los DestinationID (sin colapsar a lugar): a nivel lugar los pares repetidos
    # de un usuario se fusionan y la prueba quedaría degenerada.
    dest = pd.read_csv(resolve(cfg["paths"]["datos_dir"]) / "destinos.csv")[["DestinationID", "Type"]]
    c6 = consistencia_tipo(crudo.merge(dest, on="DestinationID")[["UserID", "Type"]], 2000, rng)
    hip.append({"id": "H6", "hipotesis": "Un mismo usuario repite el tipo de destino más que el azar",
                "prueba": "permutación (2.000) de la fracción de pares del mismo usuario con igual tipo",
                **c6, "confirmada": bool(c6["p_valor_permutacion"] < 0.05)})

    # H7: el texto de la reseña describe el destino reseñado
    rr = crudo[crudo["fuente"] == "resenas"].merge(
        pd.read_csv(resolve(cfg["paths"]["datos_dir"]) / "destinos.csv")[["DestinationID", "Type"]], on="DestinationID")
    tab7 = pd.crosstab(rr["texto"], rr["Type"])
    chi7, p7, _, _ = stats.chi2_contingency(tab7)
    hip.append({"id": "H7", "hipotesis": "El texto de la reseña corresponde al tipo de destino reseñado",
                "prueba": "chi-cuadrado texto x Type", "chi2": float(chi7), "p": float(p7),
                "resenas_playa_en_no_playa": int(((rr["texto"] == "Loved the beaches!") & (rr["Type"] != "Beach")).sum()),
                "confirmada": bool(p7 < 0.05)})

    save_json({"resumen": resumen, "hipotesis": hip}, odir / "hipotesis.json")
    pd.DataFrame(hip).to_csv(odir / "hipotesis.csv", index=False)

    # ------------------------------------------------ figuras de hipótesis
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    obs = tab.values
    resid = (obs - esperado) / np.sqrt(esperado)
    im = ax[0].imshow(resid, cmap="RdBu_r", vmin=-3, vmax=3)
    for i in range(obs.shape[0]):
        for j in range(obs.shape[1]):
            ax[0].text(j, i, f"{obs[i, j]}", ha="center", va="center", fontsize=9)
    ax[0].set_xticks(range(len(TIPOS)), TIPOS, rotation=30)
    ax[0].set_yticks(range(len(tab.index)), tab.index)
    ax[0].set_title(f"Interacciones: preferencia vs. tipo\n(color = residuo de Pearson; p={p:.2f})")
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    ax[1].bar(["Observada", "Esperada al azar"], [m["coincide"].mean(), p_esp], color=["#4C72B0", "#BBBBBB"])
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("fracción de interacciones")
    ax[1].set_title(f"Interacciones con un tipo preferido\n(binomial p={bt.pvalue:.3f})")
    for i, v in enumerate([m["coincide"].mean(), p_esp]):
        ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
    fig.tight_layout(); fig.savefig(fdir / fig_name(cfg, "preferencias_vs_tipo.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ct = pd.crosstab(m["Type"], m["rating"], normalize="index")
    ct.plot(kind="bar", stacked=True, ax=ax[0], colormap="viridis", legend=True)
    ax[0].set(title="Distribución de la calificación por tipo", ylabel="proporción", xlabel="")
    ax[0].legend(title="calificación", fontsize=7, bbox_to_anchor=(1, 1))
    ax[0].tick_params(axis="x", rotation=0)
    ax[1].boxplot([a, b], tick_labels=["coincide con\npreferencia", "no coincide"])
    ax[1].set(title=f"Calificación según la preferencia (p={mw.pvalue:.2f})", ylabel="calificación (1-5)")
    fig.tight_layout(); fig.savefig(fdir / fig_name(cfg, "calificaciones.png"), dpi=150); plt.close(fig)

    print(f"Densidad: {resumen['densidad']:.5f} · Gini destinos: {resumen['gini_items']:.3f} · "
          f"top 10 % destinos concentra {top10:.1%} de las interacciones")
    print(f"Usuarios con 1-2 interacciones: {resumen['frac_usuarios_con_1_o_2']:.1%}")
    for h in hip:
        clave = {k: v for k, v in h.items() if k in ("p", "p_chi2", "p_binomial", "p_valor_permutacion")}
        print(f"{h['id']} {'CONFIRMADA' if h['confirmada'] else 'rechazada '} {h['hipotesis']} {clave}")


if __name__ == "__main__":
    main()
