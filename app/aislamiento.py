"""Carga el código de cada módulo sin que sus archivos se pisen entre sí.

Los tres módulos tienen archivos con el mismo nombre (common.py, metricas.py, inferencia.py, ...).
Python guarda cada módulo importado en sys.modules por su nombre, así que importar los tres en un
mismo proceso haría que el segundo usara el common.py del primero. Esta clase importa los archivos
de un módulo, guarda una copia de lo que importó y, en cada llamada, vuelve a poner esa copia en
sys.modules (las funciones que importan dentro de su cuerpo encuentran así su propio common.py).
"""
from __future__ import annotations

import contextlib
import importlib
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


class Modulo:
    def __init__(self, carpeta: str, nombres: list[str]):
        self.dir = RAIZ / "models" / carpeta
        self.propios = {p.stem for p in self.dir.glob("*.py")}
        self._snapshot: dict = {}
        with self.activo():
            self.mods = {n: importlib.import_module(n) for n in nombres}
            self._snapshot = {n: sys.modules[n] for n in self.propios if n in sys.modules}

    @contextlib.contextmanager
    def activo(self):
        previos = {n: sys.modules.pop(n) for n in list(sys.modules) if n in self.propios}
        sys.modules.update(self._snapshot)
        sys.path.insert(0, str(self.dir))
        try:
            yield self
        finally:
            sys.path.remove(str(self.dir))
            for n in list(sys.modules):
                if n in self.propios:
                    self._snapshot[n] = sys.modules.pop(n)
            sys.modules.update(previos)

    def __getitem__(self, nombre):
        return self.mods[nombre]
