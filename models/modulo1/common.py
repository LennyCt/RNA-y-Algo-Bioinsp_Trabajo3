"""Utilidades compartidas del Módulo 1: configuración, rutas, semillas, tablas y dispositivo."""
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

# En Windows, joblib (scikit-learn) imprime un traceback al intentar contar núcleos físicos
# con `wmic`, que ya no existe en Windows 11. joblib solo omite ese conteo si el límite es
# MENOR que os.cpu_count(); la mitad equivale a los núcleos físicos con hyperthreading.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]          # <repo>/models/modulo1 -> <repo>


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


def get_key(cfg: dict, dotted: str):
    node = cfg
    for p in dotted.split("."):
        node = node[p]
    return node


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(MODULE_DIR / "config.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                   help="Sobrescribe valores del config, p. ej. train.lr=0.0005")
    p.add_argument("--demo", action="store_true", help="Modo demostración (< 2 minutos)")
    return p


def load_config(args) -> dict:
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = apply_overrides(cfg, args.set)
    cfg["_demo"] = bool(getattr(args, "demo", False))
    cfg["_out_dir_base"] = cfg["paths"]["out_dir"]
    if cfg["_demo"]:
        cfg["train"]["epochs"] = cfg["demo"]["epochs"]
        cfg["search"]["epochs"] = cfg["demo"]["epochs"]
        cfg["search"]["n_trials"] = cfg["demo"]["n_trials"]
        cfg["seeds"]["n"] = cfg["demo"]["seeds"]
        cfg["modelo"]["ets"]["usar"] = False
        # la demo escribe aparte para no pisar los resultados completos
        cfg["paths"]["out_dir"] = str(Path(cfg["paths"]["out_dir"]) / "demo")
    return cfg


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def out_dir(cfg: dict, *sub: str) -> Path:
    d = resolve(cfg["paths"]["out_dir"]).joinpath(*sub)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    return str(o)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- tablas (parquet si hay pyarrow)
def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df: pd.DataFrame, path_sin_ext: Path) -> Path:
    """Guarda en .parquet (pyarrow) o .csv.gz como respaldo. Devuelve la ruta escrita."""
    path_sin_ext.parent.mkdir(parents=True, exist_ok=True)
    if _has_parquet():
        p = path_sin_ext.with_suffix(".parquet")
        df.to_parquet(p, index=False)
    else:
        p = path_sin_ext.with_suffix(".csv.gz")
        df.to_csv(p, index=False)
    return p


def load_table(path_sin_ext: Path) -> pd.DataFrame:
    for ext in (".parquet", ".csv.gz", ".csv"):
        p = path_sin_ext.with_suffix(ext)
        if p.exists():
            df = pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
            for c in df.columns:
                if c in ("fecha", "origen_fecha"):
                    df[c] = pd.to_datetime(df[c])
                if c in ("ruta", "origen", "destino"):
                    df[c] = df[c].astype(str)
            return df
    raise FileNotFoundError(f"No existe {path_sin_ext}.parquet/.csv.gz (¿corrieron el paso anterior?)")


# ---------------------------------------------------------------- reproducibilidad
def set_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ruta_id(origen: str, destino: str) -> str:
    return f"{origen}-{destino}"


def ruta_inversa(ruta: str) -> str:
    o, d = ruta.split("-")
    return f"{d}-{o}"
