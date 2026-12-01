"""Utilidades compartidas: configuración, rutas, semillas y dispositivo."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[1]          # <repo>/models/modulo2 -> <repo>
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- configuración
def _parse_value(text: str):
    """Convierte el texto de --set a su tipo (int, float, bool, lista, str)."""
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


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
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
    if cfg["_demo"]:
        cfg["data"]["img_size"] = cfg["demo"]["img_size"]
        cfg["train"]["epochs"] = cfg["demo"]["epochs"]
        cfg["model"]["finetune"]["freeze_epochs"] = cfg["demo"]["freeze_epochs"]
    os.environ.setdefault("TORCH_HOME", str(resolve(cfg["paths"]["torch_home"])))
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
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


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


def try_open_rgb(path: Path):
    """Abre y decodifica la imagen. Devuelve (imagen_RGB, None) o (None, motivo_del_error).
    Sirve para detectar archivos corruptos, vacíos, con extensión equivocada o que
    OneDrive no ha descargado (archivos "solo en la nube")."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGB"), None
    except Exception as e:  # noqa: BLE001
        size = path.stat().st_size if path.exists() else -1
        with open(path, "rb") as f:
            head = f.read(12).hex(" ")
        return None, f"{type(e).__name__}: {e} | bytes={size} | cabecera={head}"


def save_invalid(rows: list[dict], path: Path):
    """Guarda la lista de imágenes que no se pudieron leer (para documentarlas en el reporte)."""
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["path", "label", "motivo"]).to_csv(path, index=False)
    if rows:
        print(f"ATENCIÓN: {len(rows)} imagen(es) no se pudieron leer y se excluyen. Detalle en {path}")
        for r in rows[:10]:
            print(f"   {r['path']}  ->  {r['motivo']}")


def list_images(data_dir: Path, classes: list[str]) -> list[tuple[str, str]]:
    """Devuelve [(ruta_relativa_al_data_dir, clase)] ordenado de forma determinista."""
    items = []
    for c in classes:
        cdir = data_dir / c
        if not cdir.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de la clase '{c}': {cdir}")
        for p in sorted(cdir.rglob("*")):
            if p.suffix.lower() in IMG_EXTS:
                items.append((p.relative_to(data_dir).as_posix(), c))
    return items
