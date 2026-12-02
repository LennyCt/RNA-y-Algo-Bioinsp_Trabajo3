"""Inferencia con el modelo guardado (sin reentrenar). La usa la aplicación web.

Uso por línea de comandos:
  python models/modulo3/inferencia.py --usuario 191 --k 10
  python models/modulo3/inferencia.py --preferencias Nature Adventure --genero Female --adultos 2 --ninos 1

Desde Python (app):
  from inferencia import Recomendador
  r = Recomendador()                        # carga outputs/runs/dos_torres/modelo.pt
  r.para_usuario(191, k=10)                 # DataFrame con los K destinos y su puntaje
  r.historial(191)                          # historial del usuario
  r.para_perfil(["Beaches", "Historical"], "Male", 2, 0, k=10)              # usuario nuevo (regla)
  r.para_perfil(["Beaches", "Historical"], "Male", 2, 0, k=10, metodo="red")
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import PREF_A_TIPO, base_parser, cargar_datos, load_config, out_dir, resolve  # noqa: E402
from metricas import enmascarar, top_k  # noqa: E402
from modelos import Codificador, ContenidoPref, DosTorres  # noqa: E402

PREFERENCIAS_DISPONIBLES = list(PREF_A_TIPO)        # lista para elegir en la app


class Recomendador:
    def __init__(self, cfg: dict | None = None, modelo_path: str | Path | None = None):
        self.cfg = cfg or load_config()
        self.usuarios, self.items, self.inter = cargar_datos(self.cfg)
        self.cod = Codificador(self.usuarios, self.items)
        path = Path(modelo_path) if modelo_path else out_dir(self.cfg, "runs", "dos_torres") / "modelo.pt"
        if not path.exists():
            raise FileNotFoundError(f"No existe {path}. Corran train.py (o copien el modelo versionado).")
        self.modelo = DosTorres.cargar(path, self.cod, self.cfg)
        self.modelo.rng = np.random.default_rng(0)
        # Regla por preferencias declaradas: la estrategia recomendada para clientes nuevos (reporte, 5.9)
        self.regla = ContenidoPref(self.cod, self.cfg, seed=0)

    def _tabla(self, idx, scores):
        t = self.items.set_index("item").loc[idx, ["item_key", "Name", "State", "Type", "BestTimeToVisit",
                                                   "Popularity"]].reset_index(drop=True)
        t.insert(0, "posicion", np.arange(1, len(idx) + 1))
        t["puntaje"] = scores
        return t.rename(columns={"item_key": "DestinationID" if self.cfg["data"]["nivel_item"] == "destino_id"
                                 else "lugar"})

    def historial(self, user_id: int) -> pd.DataFrame:
        h = self.inter[self.inter["UserID"] == user_id].merge(self.items, on="item")
        return h[["item_key", "Name", "Type", "rating", "fuente"]]

    def usuarios_existentes(self) -> list[int]:
        return sorted(self.inter["UserID"].unique().tolist())

    def para_usuario(self, user_id: int, k: int = 10, excluir_vistos: bool = True) -> pd.DataFrame:
        us = np.array([user_id])
        s = self.modelo.puntajes(us)
        if excluir_vistos:
            s = enmascarar(s, us, self.inter)
        idx = top_k(s, k)[0]
        return self._tabla(idx, s[0, idx])

    def para_perfil(self, preferencias: list[str], genero: str = "Female", adultos: int = 2, ninos: int = 0,
                    k: int = 10, metodo: str = "preferencias") -> pd.DataFrame:
        """metodo: 'preferencias' (regla: tipo preferido primero, luego Popularity) | 'red' (dos torres)."""
        malas = [p for p in preferencias if p not in PREF_A_TIPO]
        if malas:
            raise ValueError(f"Preferencias no válidas {malas}; use {PREFERENCIAS_DISPONIBLES}")
        perfil = pd.DataFrame([{"UserID": 0, "tipos_pref": [PREF_A_TIPO[p] for p in preferencias], "Gender": genero,
                                "NumberOfAdults": adultos, "NumberOfChildren": ninos}])
        s = (self.regla if metodo == "preferencias" else self.modelo).puntajes_perfil(perfil)
        idx = top_k(s, k)[0]
        return self._tabla(idx, s[0, idx])


def main():
    p = base_parser(__doc__)
    p.add_argument("--usuario", type=int)
    p.add_argument("--preferencias", nargs="*", default=None, choices=PREFERENCIAS_DISPONIBLES)
    p.add_argument("--genero", default="Female")
    p.add_argument("--adultos", type=int, default=2)
    p.add_argument("--ninos", type=int, default=0)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--metodo", choices=["preferencias", "red"], default="preferencias",
                   help="para perfiles nuevos: regla por preferencias (recomendada) o red de dos torres")
    a = p.parse_args()
    cfg = load_config(a)
    r = Recomendador(cfg)
    k = a.k or cfg["eval"]["k"]
    with pd.option_context("display.width", 200):
        if a.usuario is not None:
            print(f"Historial del usuario {a.usuario}:\n{r.historial(a.usuario).to_string(index=False)}\n")
            print(r.para_usuario(a.usuario, k).to_string(index=False))
        else:
            prefs = a.preferencias or ["Beaches", "Historical"]
            print(f"Usuario nuevo con preferencias {prefs}:")
            print(r.para_perfil(prefs, a.genero, a.adultos, a.ninos, k, a.metodo).to_string(index=False))


if __name__ == "__main__":
    main()
