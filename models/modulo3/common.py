"""Utilidades compartidas del Módulo 3: configuración, rutas, semillas y carga de datos."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]          # <repo>/models/modulo3 -> <repo>

# Preferencias declaradas por el usuario -> tipo de destino (columna Type)
PREF_A_TIPO = {"Beaches": "Beach", "Historical": "Historical", "Nature": "Nature",
               "Adventure": "Adventure", "City": "City"}
TIPOS = ["Adventure", "Beach", "City", "Historical", "Nature"]


# ---------------------------------------------------------------- configuración
def _parse_value(text: str):
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Aplica overrides tipo 'train.lr=0.0005' sobre el diccionario."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override inválido (use clave=valor): {item}")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(value)
    return cfg


def set_by_path(cfg: dict, key: str, value):
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(MODULE_DIR / "config.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                   help="Sobrescribe valores del config, p. ej. train.lr=0.001")
    p.add_argument("--demo", action="store_true", help="Modo demostración (< 2 minutos)")
    return p


def load_config(args=None, path: str | None = None, overrides: list[str] | None = None) -> dict:
    path = path or (args.config if args else str(MODULE_DIR / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = apply_overrides(cfg, (args.set if args else []) + (overrides or []))
    cfg["_demo"] = bool(getattr(args, "demo", False))
    if cfg["_demo"]:
        cfg["train"]["epochs"] = cfg["demo"]["epochs"]
        cfg["search"]["n_trials"] = cfg["demo"]["n_trials"]
        cfg["seeds"]["n"] = cfg["demo"]["n_seeds"]
    return cfg


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def out_dir(cfg: dict, *sub: str) -> Path:
    """Carpeta de salida. El análisis a nivel 'lugar' se guarda aparte, en outputs/nivel_lugar/."""
    base = resolve(cfg["paths"]["out_dir"])
    if cfg["data"]["nivel_item"] == "lugar":
        base = base / "nivel_lugar"
    if cfg.get("_demo"):
        base = base / "demo"
    d = base.joinpath(*sub)
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir(cfg: dict) -> Path:
    return out_dir(cfg, "figures")


def fig_name(cfg: dict, name: str) -> str:
    """Prefijo m3_ (y m3_lugar_ para el análisis a nivel lugar)."""
    pre = "m3_lugar_" if cfg["data"]["nivel_item"] == "lugar" else "m3_"
    return pre + name


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- reproducibilidad
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def get_device():
    # Los datos son pequeños (~2.000 interacciones): la CPU es más rápida que mover lotes a la GPU.
    import torch
    return torch.device("cpu")


# ---------------------------------------------------------------- datos
def preferencias_a_tipos(pref: str) -> list[str]:
    return [PREF_A_TIPO[p.strip()] for p in str(pref).split(",") if p.strip()]


def cargar_datos(cfg: dict):
    """Devuelve (usuarios, items, interacciones) al nivel de ítem configurado.

    - usuarios: UserID, Preferences, Gender, NumberOfAdults, NumberOfChildren, tipos_pref
    - items: item (id entero 0..n-1), item_key, Name, State, Type, BestTimeToVisit, Popularity
    - interacciones: UserID, item, rating, fuente
    """
    ddir = resolve(cfg["paths"]["datos_dir"])
    usuarios = pd.read_csv(ddir / "usuarios.csv")
    destinos = pd.read_csv(ddir / "destinos.csv")
    inter = pd.read_csv(ddir / "interacciones.csv")
    usuarios["tipos_pref"] = usuarios["Preferences"].map(preferencias_a_tipos)

    inter = inter[inter["fuente"].isin(cfg["data"]["fuentes"])]
    inter = inter[inter["rating"] >= cfg["data"]["min_rating"]]

    if cfg["data"]["nivel_item"] == "lugar":
        items = (destinos.groupby("Name", sort=True)
                 .agg(State=("State", "first"), Type=("Type", "first"),
                      BestTimeToVisit=("BestTimeToVisit", "first"), Popularity=("Popularity", "mean"))
                 .reset_index())
        items["item_key"] = items["Name"]
        inter = inter.merge(destinos[["DestinationID", "Name"]], on="DestinationID")
        inter["item_key"] = inter["Name"]
    else:
        items = destinos.sort_values("DestinationID").reset_index(drop=True)
        items["item_key"] = items["DestinationID"]
        inter = inter.copy()
        inter["item_key"] = inter["DestinationID"]
    items["item"] = np.arange(len(items))
    mapa = dict(zip(items["item_key"], items["item"]))
    inter["item"] = inter["item_key"].map(mapa)
    # Un par usuario-ítem cuenta una vez (feedback implícito); se conserva la calificación media
    inter = (inter.groupby(["UserID", "item"], as_index=False)
             .agg(rating=("rating", "mean"), fuente=("fuente", lambda s: "+".join(sorted(set(s))))))
    return usuarios, items, inter


def cargar_splits(cfg: dict) -> dict[str, pd.DataFrame]:
    sdir = out_dir(cfg, "splits")
    if not (sdir / "train.csv").exists():
        raise FileNotFoundError(f"No existe {sdir/'train.csv'}. Corra primero: python models/modulo3/particion.py")
    return {n: pd.read_csv(sdir / f"{n}.csv") for n in ["train", "val", "test", "test_nuevos"]}
