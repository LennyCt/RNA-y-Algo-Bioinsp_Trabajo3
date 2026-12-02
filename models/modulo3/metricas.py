"""Métricas de ranking: Precision@K, Recall@K, NDCG@K, cobertura del catálogo y concentración.

Definiciones (para un usuario u con conjunto relevante R_u y lista recomendada L_u^K):
  Precision@K = |L_u^K ∩ R_u| / K
  Recall@K    = |L_u^K ∩ R_u| / |R_u|
  DCG@K       = sum_{p=1..K} 1[L_u^K(p) ∈ R_u] / log2(p + 1)
  NDCG@K      = DCG@K / IDCG@K,  IDCG@K = sum_{p=1..min(K,|R_u|)} 1 / log2(p + 1)
  Cobertura@K = |∪_u L_u^K| / |catálogo|
  Gini@K      = índice de Gini de las exposiciones de cada ítem en las listas (0 = reparto uniforme)
Todas se promedian sobre usuarios (macro).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def enmascarar(scores: np.ndarray, usuarios: np.ndarray, vistos: pd.DataFrame) -> np.ndarray:
    """Pone -inf en los ítems que el usuario ya tiene (no se recomiendan de nuevo)."""
    s = scores.astype(np.float64).copy()
    pos = {u: i for i, u in enumerate(usuarios)}
    v = vistos[vistos["UserID"].isin(pos)]
    if len(v):
        s[v["UserID"].map(pos).values, v["item"].values] = -np.inf
    return s


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    orden = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1, kind="stable")
    return np.take_along_axis(idx, orden, axis=1)


def metricas_por_usuario(top: np.ndarray, usuarios: np.ndarray, relevantes: pd.DataFrame,
                         k_lista: list[int]) -> pd.DataFrame:
    rel = relevantes.groupby("UserID")["item"].apply(set).to_dict()
    filas = []
    desc = 1.0 / np.log2(np.arange(2, top.shape[1] + 2))
    for i, u in enumerate(usuarios):
        r = rel.get(u, set())
        if not r:
            continue
        hit = np.array([it in r for it in top[i]], dtype=float)
        fila = {"UserID": u, "n_relevantes": len(r)}
        for k in k_lista:
            kk = min(k, top.shape[1])
            h = hit[:kk]
            idcg = desc[: min(kk, len(r))].sum()
            fila[f"precision@{k}"] = h.sum() / kk
            fila[f"recall@{k}"] = h.sum() / len(r)
            fila[f"ndcg@{k}"] = (h * desc[:kk]).sum() / idcg
            fila[f"hit@{k}"] = float(h.sum() > 0)
        filas.append(fila)
    return pd.DataFrame(filas)


def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def concentracion(top: np.ndarray, n_items: int, k: int, pop_train: np.ndarray) -> dict:
    """Cobertura, Gini de exposiciones y sesgo de popularidad de las listas top-K."""
    t = top[:, :k]
    expo = np.bincount(t.ravel(), minlength=n_items)
    umbral = np.quantile(pop_train, 0.9)
    return {
        f"cobertura@{k}": float((expo > 0).mean()),
        f"gini@{k}": gini(expo),
        f"frac_top10pct_populares@{k}": float(np.isin(t, np.where(pop_train >= umbral)[0]).mean()),
        f"pop_media_recomendados@{k}": float(pop_train[t].mean()),
    }


def bootstrap_ic(valores: np.ndarray, n: int, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(valores, dtype=float)
    medias = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.quantile(medias, alpha / 2)), float(np.quantile(medias, 1 - alpha / 2))


def valor_azar(n_candidatos: np.ndarray, k: int) -> dict:
    """Valor esperado de Recall@K e Hit@K de un recomendador aleatorio con 1 ítem relevante:
    K / (número de candidatos no vistos)."""
    return {f"recall@{k}": float(np.mean(np.minimum(k / n_candidatos, 1.0)))}
