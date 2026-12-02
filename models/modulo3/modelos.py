"""Recomendadores del Módulo 3.

Referencia (clásicos):
  Aleatorio          nivel de azar (para saber si los demás aprenden algo)
  Popularidad        más interacciones en entrenamiento; desempate por el atributo Popularity
  ContenidoPref      regla: destinos cuyo tipo coincide con las preferencias declaradas, por Popularity
  ItemKNN            vecinos más cercanos ítem-ítem con similitud coseno (Sarwar et al., 2001)
  IALS               factorización de matrices para feedback implícito (Hu, Koren y Volinsky, 2008)
Red neuronal:
  DosTorres          torre de usuario (id + preferencias + género + grupo) y torre de destino
                     (id + tipo + estado + temporada + Popularity); puntaje = producto punto.

Interfaz común:
  fit(train, val=None)                      -> self
  puntajes(user_ids)                        -> matriz (n_usuarios x n_items)
  puntajes_perfil(perfiles: DataFrame)      -> igual, para usuarios SIN historial (arranque en frío)
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd

from common import TIPOS

RUIDO = 1e-6   # desempate aleatorio pequeño: evita que los empates favorezcan los ids bajos


# ---------------------------------------------------------------- codificación de contenido
class Codificador:
    """Variables de contenido de usuarios e ítems en matrices numéricas."""

    def __init__(self, usuarios: pd.DataFrame, items: pd.DataFrame):
        self.cat_u = {"Gender": sorted(usuarios["Gender"].unique()),
                      "NumberOfAdults": sorted(usuarios["NumberOfAdults"].unique()),
                      "NumberOfChildren": sorted(usuarios["NumberOfChildren"].unique())}
        self.cat_i = {c: sorted(items[c].unique()) for c in ["Type", "State", "BestTimeToVisit"]}
        self.pop_mu, self.pop_sd = items["Popularity"].mean(), items["Popularity"].std() + 1e-9
        self.items = items
        self.X_items = self.items_feats(items)
        self.usuarios = usuarios.set_index("UserID")

    def user_feats(self, perfiles: pd.DataFrame) -> np.ndarray:
        bloques = [np.array([[t in s for t in TIPOS] for s in perfiles["tipos_pref"]], dtype=np.float32)]
        for c, cats in self.cat_u.items():
            bloques.append((perfiles[c].values[:, None] == np.array(cats)[None]).astype(np.float32))
        return np.concatenate(bloques, axis=1)

    def items_feats(self, items: pd.DataFrame) -> np.ndarray:
        bloques = [(items[c].values[:, None] == np.array(cats)[None]).astype(np.float32)
                   for c, cats in self.cat_i.items()]
        bloques.append(((items["Popularity"].values - self.pop_mu) / self.pop_sd)[:, None].astype(np.float32))
        return np.concatenate(bloques, axis=1)

    def perfiles(self, user_ids) -> pd.DataFrame:
        return self.usuarios.loc[list(user_ids)].reset_index()


class Base:
    nombre = "base"
    estocastico = False

    def __init__(self, cod: Codificador, cfg: dict, seed: int = 0, **hp):
        self.cod, self.cfg, self.seed, self.hp = cod, cfg, seed, hp
        self.n_items = len(cod.items)
        self.rng = np.random.default_rng(seed)
        self.n_parametros = 0

    def _ruido(self, n):
        return RUIDO * self.rng.random((n, self.n_items))

    def fit(self, train, val=None):
        self.pop_train = np.bincount(train["item"].values, minlength=self.n_items).astype(float)
        return self

    def puntajes_perfil(self, perfiles: pd.DataFrame) -> np.ndarray:
        """Por defecto, sin historial no hay nada personal: se recurre a popularidad."""
        return np.tile(self._pop_score(), (len(perfiles), 1)) + self._ruido(len(perfiles))

    def _pop_score(self):
        attr = (self.cod.items["Popularity"].values - 7.0) / 10.0      # en [0,05; 0,25] < 1 interacción
        return self.pop_train + attr


class Aleatorio(Base):
    nombre = "Aleatorio"
    estocastico = True

    def puntajes(self, user_ids):
        return self.rng.random((len(user_ids), self.n_items))

    def puntajes_perfil(self, perfiles):
        return self.puntajes(perfiles["UserID"].values)


class Popularidad(Base):
    nombre = "Popularidad"

    def puntajes(self, user_ids):
        base = self._pop_score() if self.cfg["referencia"]["popularidad"]["desempate"] == "atributo" \
            else self.pop_train
        return np.tile(base, (len(user_ids), 1)) + self._ruido(len(user_ids))

    def puntajes_perfil(self, perfiles):
        return self.puntajes(perfiles["UserID"].values)


class ContenidoPref(Base):
    """Arranque en frío por reglas: tipo preferido primero, luego Popularity del destino."""
    nombre = "Contenido (preferencias)"

    def puntajes_perfil(self, perfiles):
        tipo = self.cod.items["Type"].values
        coincide = np.array([[t in s for t in tipo] for s in perfiles["tipos_pref"]], dtype=float)
        attr = (self.cod.items["Popularity"].values - 7.0) / 10.0
        return coincide + attr[None] + self._ruido(len(perfiles))

    def puntajes(self, user_ids):
        return self.puntajes_perfil(self.cod.perfiles(user_ids))


class ItemKNN(Base):
    nombre = "ItemKNN"

    def fit(self, train, val=None):
        super().fit(train)
        k, shrink = self.hp.get("k_vecinos", 50), self.hp.get("shrink", 0)
        self.n_u = int(max(self.cod.usuarios.index.max(), train["UserID"].max())) + 1
        R = np.zeros((self.n_u, self.n_items), dtype=np.float32)
        R[train["UserID"].values, train["item"].values] = 1.0
        co = R.T @ R
        norma = np.sqrt(np.diag(co))
        S = co / (np.outer(norma, norma) + shrink + 1e-9)
        np.fill_diagonal(S, 0.0)
        if k < self.n_items:
            corte = np.partition(S, -k, axis=1)[:, -k][:, None]
            S = np.where(S >= corte, S, 0.0)
        self.R, self.S = R, S.astype(np.float32)
        return self

    def puntajes(self, user_ids):
        return self.R[np.asarray(user_ids)] @ self.S + self._ruido(len(user_ids))


class IALS(Base):
    """min sum_{u,i} c_ui (p_ui - x_u^T y_i)^2 + reg (||X||^2 + ||Y||^2),  c_ui = 1 + alpha r_ui."""
    nombre = "iALS"
    estocastico = True

    def fit(self, train, val=None):
        super().fit(train)
        f, reg, alpha = self.hp.get("factores", 32), self.hp.get("reg", 0.1), self.hp.get("alpha", 10)
        it = self.hp.get("iteraciones", 15)
        self.n_u = int(max(self.cod.usuarios.index.max(), train["UserID"].max())) + 1
        X = self.rng.normal(0, 0.01, (self.n_u, f))
        Y = self.rng.normal(0, 0.01, (self.n_items, f))
        por_u = train.groupby("UserID")["item"].apply(np.array).to_dict()
        por_i = train.groupby("item")["UserID"].apply(np.array).to_dict()

        def resolver(A, B, filas):
            BtB = B.T @ B
            I = reg * np.eye(f)
            for a, idx in filas.items():
                Bi = B[idx]
                M = BtB + alpha * Bi.T @ Bi + I            # (c-1) = alpha en los observados
                A[a] = np.linalg.solve(M, (1 + alpha) * Bi.sum(axis=0))
            return A

        for _ in range(it):
            X[:] = 0.0
            X = resolver(X, Y, por_u)
            Y[:] = 0.0
            Y = resolver(Y, X, por_i)
        self.X, self.Y = X, Y
        self.n_parametros = int(X.size + Y.size)
        return self

    def puntajes(self, user_ids):
        return self.X[np.asarray(user_ids)] @ self.Y.T + self._ruido(len(user_ids))


# ---------------------------------------------------------------- red neuronal de dos torres
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def construir_red(n_users, n_items, d_u, d_i, mcfg):
    torch, nn = _torch()

    def mlp(d_in, hidden, d_out, p):
        capas, d = [], d_in
        for h in hidden:
            capas += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)]
            d = h
        capas.append(nn.Linear(d, d_out))
        return nn.Sequential(*capas)

    class DosTorresNet(nn.Module):
        def __init__(self):
            super().__init__()
            e = mcfg["emb_dim"] if mcfg["usar_ids"] else 0
            self.usar_ids = mcfg["usar_ids"]
            if self.usar_ids:
                self.emb_u = nn.Embedding(n_users, e)       # índice 0 = usuario desconocido
                self.emb_i = nn.Embedding(n_items, e)
                nn.init.normal_(self.emb_u.weight, std=0.05)
                nn.init.normal_(self.emb_i.weight, std=0.05)
            self.torre_u = mlp(e + d_u, mcfg["hidden"], mcfg["out_dim"], mcfg["dropout"])
            self.torre_i = mlp(e + d_i, mcfg["hidden"], mcfg["out_dim"], mcfg["dropout"])

        def usuario(self, uid, xu):
            z = torch.cat([self.emb_u(uid), xu], 1) if self.usar_ids else xu
            return self.torre_u(z)

        def item(self, iid, xi):
            z = torch.cat([self.emb_i(iid), xi], 1) if self.usar_ids else xi
            return self.torre_i(z)

    return DosTorresNet()


class DosTorres(Base):
    nombre = "Dos torres (red neuronal)"
    estocastico = True

    def fit(self, train, val=None, log=False):
        torch, nn = _torch()
        import torch.nn.functional as F
        super().fit(train)
        torch.manual_seed(self.seed)
        mcfg, tcfg = self.cfg["model"], self.cfg["train"]
        k = self.cfg["eval"]["k"]
        self.n_users = int(self.cod.usuarios.index.max()) + 1
        self.Xu_all = torch.tensor(self._feats_todos(), dtype=torch.float32)
        self.Xi = torch.tensor(self.cod.X_items, dtype=torch.float32)
        self.red = construir_red(self.n_users, self.n_items, self.Xu_all.shape[1], self.Xi.shape[1], mcfg)
        self.n_parametros = int(sum(p.numel() for p in self.red.parameters() if p.requires_grad))
        opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[tcfg["optimizer"]]
        kw = {"momentum": 0.9} if tcfg["optimizer"] == "sgd" else {}
        opt = opt_cls(self.red.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]), **kw)
        gen = torch.Generator().manual_seed(self.seed)

        U = torch.tensor(train["UserID"].values, dtype=torch.long)
        I = torch.tensor(train["item"].values, dtype=torch.long)
        n = len(U)
        mejor, mejor_estado, sin_mejora, self.historia = -np.inf, None, 0, []
        vistos_val = train
        t0 = time.time()
        for ep in range(1, tcfg["epochs"] + 1):
            self.red.train()
            perm = torch.randperm(n, generator=gen)
            tot = 0.0
            for b in range(0, n, tcfg["batch_size"]):
                idx = perm[b:b + tcfg["batch_size"]]
                loss = self._perdida(U[idx], I[idx], gen, F, mcfg["p_id_desconocido"], entrenando=True)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            fila = {"epoca": ep, "loss_train": tot / n}
            if val is not None and len(val):
                self.red.eval()
                with torch.no_grad():
                    g = torch.Generator().manual_seed(999)
                    fila["loss_val"] = float(self._perdida(torch.tensor(val["UserID"].values),
                                                           torch.tensor(val["item"].values), g, F, 0.0,
                                                           entrenando=False))
                fila["ndcg_val"] = ndcg_rapido(self, val, vistos_val, k)
                # criterio de parada: pérdida de validación (suave) o NDCG@K de validación (ruidoso)
                crit = -fila["loss_val"] if tcfg.get("criterio_parada", "loss") == "loss" else fila["ndcg_val"]
                if crit > mejor + 1e-9:
                    mejor, sin_mejora = crit, 0
                    mejor_estado = copy.deepcopy(self.red.state_dict())
                    self.mejor_epoca = ep
                else:
                    sin_mejora += 1
            self.historia.append(fila)
            if log:
                print({k_: round(v, 4) if isinstance(v, float) else v for k_, v in fila.items()})
            if val is not None and sin_mejora >= tcfg["patience"]:
                break
        if mejor_estado is not None:
            self.red.load_state_dict(mejor_estado)
        self.tiempo_s = time.time() - t0
        self.red.eval()
        return self

    def _feats_todos(self):
        """Matriz de contenido de todos los usuarios indexada por UserID (fila 0 = ceros)."""
        perf = self.cod.usuarios.reset_index()
        X = np.zeros((self.n_users, self.cod.user_feats(perf.iloc[:1]).shape[1]), dtype=np.float32)
        X[perf["UserID"].values] = self.cod.user_feats(perf)
        return X

    def _perdida(self, u, i, gen, F, p_desc, entrenando):
        torch, _ = _torch()
        tcfg = self.cfg["train"]
        xu = self.Xu_all[u]
        if entrenando and p_desc > 0:
            u = torch.where(torch.rand(len(u), generator=gen) < p_desc, torch.zeros_like(u), u)
        eu = self.red.usuario(u, xu)
        ei = self.red.item(i, self.Xi[i])
        pos = (eu * ei).sum(1)
        if tcfg["loss"] == "softmax":
            logits = eu @ ei.T                       # negativos = los demás destinos del lote
            igual = i[None, :] == i[:, None]         # el mismo destino repetido no es negativo
            logits = logits.masked_fill(igual & ~torch.eye(len(i), dtype=torch.bool), -1e9)
            return F.cross_entropy(logits, torch.arange(len(i)))
        nn_ = tcfg["n_neg"]
        j = torch.randint(0, self.n_items, (len(i), nn_), generator=gen)
        ej = self.red.item(j.reshape(-1), self.Xi[j.reshape(-1)]).reshape(len(i), nn_, -1)
        neg = (eu[:, None, :] * ej).sum(2)
        if tcfg["loss"] == "bpr":
            return -F.logsigmoid(pos[:, None] - neg).mean()
        # bce: -[log σ(s_pos) + sum_j log(1 - σ(s_neg_j))], promediado por positivo
        return (F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos), reduction="sum")
                + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg), reduction="sum")) / len(i)

    def _emb_items(self):
        torch, _ = _torch()
        with torch.no_grad():
            return self.red.item(torch.arange(self.n_items), self.Xi)

    def puntajes(self, user_ids):
        torch, _ = _torch()
        u = torch.tensor(np.asarray(user_ids), dtype=torch.long)
        with torch.no_grad():
            eu = self.red.usuario(u, self.Xu_all[u])
            return (eu @ self._emb_items().T).numpy() + self._ruido(len(u))

    def puntajes_perfil(self, perfiles):
        torch, _ = _torch()
        xu = torch.tensor(self.cod.user_feats(perfiles), dtype=torch.float32)
        u = torch.zeros(len(perfiles), dtype=torch.long)         # id desconocido
        with torch.no_grad():
            eu = self.red.usuario(u, xu)
            return (eu @ self._emb_items().T).numpy() + self._ruido(len(perfiles))

    def embeddings_items(self) -> np.ndarray:
        return self._emb_items().numpy()

    # -------- guardar / cargar (la app usa el modelo guardado, sin reentrenar)
    def guardar(self, path):
        torch, _ = _torch()
        torch.save({"state": self.red.state_dict(), "model_cfg": self.cfg["model"], "n_users": self.n_users,
                    "pop_train": self.pop_train, "historia": self.historia}, path)

    @classmethod
    def cargar(cls, path, cod, cfg):
        torch, _ = _torch()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = copy.deepcopy(cfg)
        cfg["model"] = ck["model_cfg"]
        m = cls(cod, cfg)
        m.n_users = ck["n_users"]
        m.pop_train = ck["pop_train"]
        m.historia = ck.get("historia", [])
        m.Xu_all = torch.tensor(m._feats_todos(), dtype=torch.float32)
        m.Xi = torch.tensor(cod.X_items, dtype=torch.float32)
        m.red = construir_red(m.n_users, m.n_items, m.Xu_all.shape[1], m.Xi.shape[1], cfg["model"])
        m.red.load_state_dict(ck["state"])
        m.red.eval()
        m.n_parametros = int(sum(p.numel() for p in m.red.parameters()))
        return m


def ndcg_rapido(modelo, rel: pd.DataFrame, vistos: pd.DataFrame, k: int) -> float:
    """NDCG@K medio sobre los usuarios de `rel` (para selección y parada temprana)."""
    from metricas import enmascarar, metricas_por_usuario, top_k
    us = np.sort(rel["UserID"].unique())
    s = enmascarar(modelo.puntajes(us), us, vistos)
    return float(metricas_por_usuario(top_k(s, k), us, rel, [k])[f"ndcg@{k}"].mean())


MODELOS = {"aleatorio": Aleatorio, "popularidad": Popularidad, "contenido": ContenidoPref,
           "itemknn": ItemKNN, "ials": IALS, "dos_torres": DosTorres}
