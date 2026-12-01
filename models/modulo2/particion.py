"""Paso 2. Detección de duplicados, agrupación por sesión y partición sin fuga.

Hallazgo con los datos reales: la mayoría de imágenes (640x480, nombres img_#.jpg) son
cuadros de una misma sesión de grabación: el mismo conductor, en el mismo carro y con el
mismo fondo, haciendo distintas acciones. Si un cuadro de una sesión queda en entrenamiento
y otro en prueba, el modelo puede "reconocer al conductor" en vez de la acción y la métrica
de prueba se infla. El conjunto no trae identificador de conductor, así que se aproxima:

  1. Duplicados estrictos: pHash (64 bits, también contra la versión espejada) con
     Hamming <= umbral, o similitud coseno de embeddings >= umbral alto. Son copias o
     versiones aumentadas de la misma foto. Se unen con union-find.
  2. Sesiones: agrupamiento jerárquico (Ward) de los embeddings L2-normalizados de una CNN
     preentrenada congelada en `grouping.n_clusters` grupos. Estos grupos capturan
     conductor/carro/fondo; cada uno debe contener varias clases (se reporta).
  3. Grupo final = unión de 1 y 2. StratifiedGroupKFold manda cada grupo completo a una
     sola partición conservando, en lo posible, la proporción de clases.
  4. Verificación directa imagen contra imagen: ninguna imagen de validación/prueba puede
     tener un duplicado estricto en entrenamiento.

Además se etiqueta la fuente de cada imagen según el patrón del nombre de archivo
(columna `fuente`), para analizar el desempeño por fuente.

Salidas:
  outputs/splits/split.csv              path, label, fuente, group, split
  outputs/splits/pares_duplicados.csv   pares de duplicados estrictos y método
  outputs/splits/grupos.csv             tamaño y mezcla de clases de cada grupo
  outputs/splits/duplicados_etiquetas_distintas.csv   casi copias con etiquetas distintas (revisar)
  outputs/splits/verificacion.json      resumen de la verificación
  outputs/figures/m2_distribucion_particiones.png
  outputs/figures/m2_ejemplos_duplicados.png
  outputs/figures/m2_ejemplos_grupos.png
  outputs/figures/m2_verificacion_fuga.png

Uso:  python models/modulo2/particion.py
      python models/modulo2/particion.py --set grouping.n_clusters=200
      python models/modulo2/particion.py --set grouping.method=none      (solo duplicados estrictos)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold

from common import (base_parser, list_images, load_config, out_dir, resolve, save_invalid,
                    save_json, try_open_rgb)

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------- pHash
def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


def phash(im: Image.Image, hash_size: int = 8, factor: int = 4) -> np.ndarray:
    """pHash clásico: DCT 2D de la imagen en gris de 32x32 y signo respecto a la mediana
    del bloque de bajas frecuencias. Devuelve hash_size*hash_size/8 bytes."""
    n = hash_size * factor
    g = np.asarray(im.convert("L").resize((n, n), Image.LANCZOS), dtype=np.float64)
    d = _dct_matrix(n)
    low = (d @ g @ d.T)[:hash_size, :hash_size]
    bits = (low > np.median(low)).flatten()
    return np.packbits(bits)


def hamming_pairs(h_a: np.ndarray, h_b: np.ndarray, thr: int, same: bool, chunk: int = 256):
    """Pares (i, j, distancia) con Hamming <= thr entre filas de h_a y h_b.
    Si same=True solo devuelve i < j. También devuelve la distancia mínima de cada fila de h_a."""
    out, min_d = [], np.full(len(h_a), 10**6, dtype=np.int32)
    for s in range(0, len(h_a), chunk):
        x = h_a[s:s + chunk, None, :] ^ h_b[None, :, :]
        d = _POPCOUNT[x].sum(-1, dtype=np.int32)
        if same:
            ii = np.arange(s, s + len(d))[:, None]
            d = np.where(np.arange(len(h_b))[None, :] <= ii, 10**6, d)
        min_d[s:s + len(d)] = d.min(1)
        i, j = np.nonzero(d <= thr)
        out.extend(zip((i + s).tolist(), j.tolist(), d[i, j].tolist()))
    return out, min_d


# ---------------------------------------------------------------- embeddings (opcional)
def embedding_pairs(paths, cfg, thr: float):
    """Pares con similitud coseno >= thr usando una red preentrenada congelada."""
    import torch
    from nets import extract_features
    feats = extract_features(paths, cfg, backbone=cfg["model"]["baseline"]["backbone"])
    f = torch.nn.functional.normalize(torch.from_numpy(feats).float(), dim=1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = f.to(dev)
    pairs = []
    for s in range(0, len(f), 1024):
        sim = f[s:s + 1024] @ f.T
        idx = torch.arange(s, s + len(sim), device=dev)[:, None]
        sim = torch.where(torch.arange(len(f), device=dev)[None, :] <= idx,
                          torch.tensor(-1.0, device=dev), sim)
        i, j = torch.nonzero(sim >= thr, as_tuple=True)
        pairs.extend(zip((i + s).tolist(), j.tolist(), sim[i, j].tolist()))
    return pairs, feats


# ---------------------------------------------------------------- union-find
class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def fuente(path: str) -> str:
    """Fuente aproximada según el patrón del nombre del archivo."""
    import re
    name = path.rsplit("/", 1)[-1]
    if re.fullmatch(r"img_\d+\.jpg", name):
        return "img_640x480"
    if re.fullmatch(r"\d{4}-\d{2}-\d{4}-\d{2}-\d{2}\.png", name):
        return "png_fecha"
    if name.startswith(("IMG_", "photo_", "Screenshot_")):
        return "celular"
    return "otra"


def group_split(labels, groups, frac, seed):
    """Devuelve máscara booleana de la partición 'frac' respetando grupos y estratos."""
    n_splits = max(2, int(round(1 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, hold = next(sgkf.split(np.zeros(len(labels)), labels, groups))
    mask = np.zeros(len(labels), dtype=bool)
    mask[hold] = True
    return mask


def _desbalance(mask, labels, fuentes, frac):
    """Qué tan lejos queda una partición de las proporciones globales (0 = perfecta)."""
    def dist(v):
        g = pd.Series(v).value_counts(normalize=True)
        p = pd.Series(v[mask]).value_counts(normalize=True).reindex(g.index, fill_value=0)
        return float((p - g).abs().max())
    return dist(labels) + 0.5 * dist(fuentes) + abs(mask.mean() - frac)


def balanced_split(labels, fuentes, groups, scfg, seed):
    """Prueba n_intentos repartos de grupos y conserva el más parecido a las proporciones
    globales de clase y de fuente. Solo usa etiquetas y fuentes, nunca resultados de modelos."""
    val_frac = scfg["val_size"] / (1 - scfg["test_size"])
    best = None
    for t in range(scfg.get("n_intentos", 1)):
        test = group_split(labels, groups, scfg["test_size"], seed + t)
        rest = np.nonzero(~test)[0]
        val_rest = group_split(labels[rest], groups[rest], val_frac, seed + 10_000 + t)
        val = np.zeros(len(labels), dtype=bool)
        val[rest[val_rest]] = True
        score = (_desbalance(test, labels, fuentes, scfg["test_size"])
                 + _desbalance(val, labels, fuentes, scfg["val_size"]))
        if best is None or score < best[0]:
            best = (score, t, test, val)
    score, t, test, val = best
    split = np.array(["train"] * len(labels), dtype=object)
    split[test] = "test"
    split[val] = "val"
    return split, {"intento_elegido": t, "intentos": scfg.get("n_intentos", 1),
                   "desbalance": round(score, 4)}


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    dcfg, scfg = cfg["dedup"], cfg["split"]
    data_dir = resolve(cfg["paths"]["data_dir"])
    sdir, figs = out_dir(cfg, "splits"), out_dir(cfg, "figures")

    items = list_images(data_dir, cfg["classes"])
    print(f"{len(items)} imágenes encontradas. Calculando pHash...")

    h, hf, paths, labels, invalid = [], [], [], [], []
    for p, c in items:
        im, err = try_open_rgb(data_dir / p)
        if err:
            invalid.append(dict(path=p, label=c, motivo=err))
            continue
        paths.append(p)
        labels.append(c)
        h.append(phash(im, dcfg["hash_size"]))
        if dcfg["check_flip"]:
            hf.append(phash(ImageOps.mirror(im), dcfg["hash_size"]))
    save_invalid(invalid, sdir / "imagenes_invalidas.csv")
    labels = np.array(labels)
    print(f"{len(paths)} imágenes válidas.")
    h = np.stack(h)
    thr = dcfg["hamming_threshold"]

    dsu = DSU(len(paths))
    pair_rows = []
    pairs, _ = hamming_pairs(h, h, thr, same=True)
    pair_rows += [(i, j, d, "phash") for i, j, d in pairs]
    if dcfg["check_flip"]:
        hf = np.stack(hf)
        pairs, _ = hamming_pairs(h, hf, thr, same=False)   # no es simétrico: todas las parejas
        pair_rows += [(i, j, d, "phash_espejo") for i, j, d in pairs if i != j]

    feats = None
    if dcfg.get("use_embeddings"):
        try:
            print("Calculando embeddings para similitud coseno...")
            pairs, feats = embedding_pairs(paths, cfg, dcfg["cosine_threshold"])
            pair_rows += [(i, j, round(s, 4), "coseno") for i, j, s in pairs]
        except ImportError:
            print("PyTorch no disponible: se usa solo pHash.")

    for i, j, _, _ in pair_rows:
        dsu.union(i, j)
    dup_groups = np.array([dsu.find(i) for i in range(len(paths))])

    gcfg = cfg.get("grouping", {"method": "none"})
    groups = dup_groups.copy()
    if gcfg["method"] == "cluster" and feats is not None:
        # La unidad que se agrupa es el grupo de duplicados completo (embedding promedio),
        # así una foto y su copia espejada nunca terminan en sesiones distintas.
        units, inv_idx = np.unique(dup_groups, return_inverse=True)
        fn = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        uf = np.zeros((len(units), fn.shape[1]))
        np.add.at(uf, inv_idx, fn)
        uf /= np.linalg.norm(uf, axis=1, keepdims=True)
        k = min(gcfg["n_clusters"], len(units) // 2)
        print(f"Agrupando por sesión: Ward sobre {len(units)} unidades, {k} grupos...")
        clus = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(uf)
        groups = clus[inv_idx]
    elif gcfg["method"] == "cluster":
        print("Sin embeddings: no se puede agrupar por sesión; solo duplicados estrictos.")
    gsize = pd.Series(groups).value_counts()
    print(f"{gsize.size} grupos finales. Más grande: {gsize.iloc[0]} imágenes "
          f"({gsize.iloc[0] / len(paths):.1%}); mediana: {int(gsize.median())}")
    if gsize.iloc[0] > scfg["test_size"] * len(paths):
        print("ATENCIÓN: el grupo más grande es mayor que la partición de prueba; "
              "suban grouping.n_clusters o bajen los umbrales de duplicados.")

    pdf = pd.DataFrame(pair_rows, columns=["i", "j", "valor", "metodo"])
    pdf["path_i"] = [paths[i] for i in pdf.i]
    pdf["path_j"] = [paths[j] for j in pdf.j]
    pdf["label_i"] = labels[pdf.i] if len(pdf) else []
    pdf["label_j"] = labels[pdf.j] if len(pdf) else []
    pdf.to_csv(sdir / "pares_duplicados.csv", index=False)

    # Partición por grupos (el reparto más balanceado entre n_intentos)
    seed = cfg["seed"]
    fuentes = np.array([fuente(p) for p in paths])
    split, info_split = balanced_split(labels, fuentes, groups, scfg, seed)
    print(f"Reparto elegido: intento {info_split['intento_elegido']} de {info_split['intentos']} "
          f"(desbalance = {info_split['desbalance']})")

    df = pd.DataFrame(dict(path=paths, label=labels, fuente=fuentes,
                           group=groups, split=split))
    df.to_csv(sdir / "split.csv", index=False)
    ginfo = df.groupby("group").agg(n=("path", "size"), split=("split", "first"),
                                    n_clases=("label", "nunique"),
                                    clase_mayoritaria=("label", lambda x: x.value_counts().index[0]),
                                    frac_mayoritaria=("label", lambda x: x.value_counts(normalize=True).iloc[0]),
                                    fuentes=("fuente", lambda x: ",".join(sorted(set(x)))))
    ginfo.sort_values("n", ascending=False).to_csv(sdir / "grupos.csv")

    # ---------------- verificación directa: no usa los grupos, compara imagen contra imagen
    tr = np.nonzero(split == "train")[0]
    verif = {"metodo": "vecino más cercano en entrenamiento para cada imagen de val/test",
             "umbral_hamming": thr, "imagenes_invalidas_excluidas": len(invalid)}
    min_by_split = {}
    for s in ["val", "test"]:
        idx = np.nonzero(split == s)[0]
        _, d1 = hamming_pairs(h[idx], h[tr], thr=-1, same=False)
        dmin = d1
        if dcfg["check_flip"]:
            _, d2 = hamming_pairs(h[idx], hf[tr], thr=-1, same=False)
            dmin = np.minimum(d1, d2)
        min_by_split[s] = dmin
        verif[s] = {"n": int(len(idx)),
                    "hamming_min": int(dmin.min()),
                    "n_bajo_umbral": int((dmin <= thr).sum())}
        if feats is not None:
            f = feats / np.linalg.norm(feats, axis=1, keepdims=True)
            cmax = (f[idx] @ f[tr].T).max(1)
            verif[s]["coseno_max"] = float(cmax.max())
            verif[s]["n_sobre_umbral_coseno"] = int((cmax >= dcfg["cosine_threshold"]).sum())
    verif["grupos_mezclan_particiones"] = int(df.groupby("group")["split"].nunique().gt(1).sum())
    dup_size = pd.Series(dup_groups).value_counts()
    verif["imagenes_con_duplicado_estricto"] = int(dup_size[dup_size > 1].sum())
    verif["grupos_de_duplicados_estrictos"] = int((dup_size > 1).sum())
    dd = pd.DataFrame(dict(grupo_dup=dup_groups, path=paths, label=labels, split=split))
    mixed = dd.groupby("grupo_dup")["label"].transform("nunique") > 1
    dd[mixed].sort_values(["grupo_dup", "label"]).to_csv(
        sdir / "duplicados_etiquetas_distintas.csv", index=False)
    verif["duplicados_estrictos_con_etiquetas_distintas"] = int(dd[mixed].grupo_dup.nunique())
    verif["reparto"] = info_split
    verif["grupos_finales"] = int(gsize.size)
    verif["grupo_mas_grande"] = int(gsize.iloc[0])
    verif["mediana_tamano_grupo"] = float(gsize.median())
    verif["grupos_con_varias_clases"] = int((ginfo.n_clases > 1).sum())
    verif["fuentes"] = pd.crosstab(df.fuente, df.split).to_dict()
    verif["conteo"] = df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()
    save_json(verif, sdir / "verificacion.json")

    print(pd.crosstab(df.label, df.split, margins=True))
    print(pd.crosstab(df.fuente, df.split, margins=True))
    print(f"Duplicados estrictos: {verif['imagenes_con_duplicado_estricto']} imágenes en "
          f"{verif['grupos_de_duplicados_estrictos']} grupos; con etiquetas distintas "
          f"(posibles errores de etiqueta, revisar): {verif['duplicados_estrictos_con_etiquetas_distintas']}")
    print(f"Grupos finales con más de una clase: {verif['grupos_con_varias_clases']} de {verif['grupos_finales']}")
    ok = all(verif[s]["n_bajo_umbral"] == 0 for s in ["val", "test"]) \
        and verif["grupos_mezclan_particiones"] == 0
    print("VERIFICACIÓN:", "sin fuga detectada" if ok else "¡HAY FUGA! revise verificacion.json")

    # ---------------- figuras
    ct = pd.crosstab(df.label, df.split).reindex(columns=["train", "val", "test"])
    ax = ct.plot(kind="bar", figsize=(8, 4))
    ax.set_ylabel("Número de imágenes")
    ax.set_title("Imágenes por clase y partición")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(figs / "m2_distribucion_particiones.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    for s, dmin in min_by_split.items():
        ax.hist(dmin, bins=range(0, 40), alpha=0.6, label=s)
    ax.axvline(thr + 0.5, color="red", ls="--", label=f"umbral = {thr}")
    ax.set_xlabel("Distancia de Hamming al vecino más cercano en entrenamiento")
    ax.set_ylabel("Imágenes")
    ax.set_title("Verificación de fuga entre particiones")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "m2_verificacion_fuga.png", dpi=150)
    plt.close(fig)

    if len(pdf):
        ex = pdf.sample(min(6, len(pdf)), random_state=seed)
        fig, axes = plt.subplots(len(ex), 2, figsize=(5, 2.5 * len(ex)), squeeze=False)
        for k, r in enumerate(ex.itertuples()):
            for c, p in enumerate([r.path_i, r.path_j]):
                with Image.open(data_dir / p) as im:
                    axes[k, c].imshow(im.convert("RGB"))
                axes[k, c].axis("off")
            axes[k, 0].set_title(f"{r.metodo}: {r.valor}", fontsize=8, loc="left")
        fig.tight_layout()
        fig.savefig(figs / "m2_ejemplos_duplicados.png", dpi=110)
        plt.close(fig)

    # Ejemplos de grupos de sesión: 4 grupos, 5 imágenes de clases distintas cada uno
    rng = np.random.default_rng(seed)
    cand = ginfo[(ginfo.n >= 5) & (ginfo.n_clases >= 3)].index.to_numpy()
    if len(cand):
        sel = rng.choice(cand, size=min(4, len(cand)), replace=False)
        fig, axes = plt.subplots(len(sel), 5, figsize=(12, 2.4 * len(sel)), squeeze=False)
        for r, g in enumerate(sel):
            sub = df[df.group == g].groupby("label", group_keys=False).head(1).head(5)
            for c in range(5):
                axes[r, c].axis("off")
            for c, row in enumerate(sub.itertuples()):
                with Image.open(data_dir / row.path) as im:
                    axes[r, c].imshow(im.convert("RGB"))
                axes[r, c].set_title(f"{row.label}\n({row.split})", fontsize=7)
            axes[r, 0].text(-0.1, 0.5, f"grupo {g}\nn={ginfo.loc[g, 'n']}", fontsize=8,
                            transform=axes[r, 0].transAxes, ha="right", va="center")
        fig.suptitle("Grupos de sesión: el mismo conductor y fondo en clases distintas")
        fig.tight_layout()
        fig.savefig(figs / "m2_ejemplos_grupos.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
