"""Datos, transformaciones y arquitecturas (PyTorch)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from common import out_dir, resolve

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- transformaciones
def eval_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(img_size: int, aug: dict):
    t = [transforms.RandomResizedCrop(img_size, scale=tuple(aug["random_resized_crop_scale"]),
                                      ratio=(0.9, 1.1))]
    if aug.get("hflip"):
        t.append(transforms.RandomHorizontalFlip())
    if aug.get("rotation_deg"):
        t.append(transforms.RandomRotation(aug["rotation_deg"]))
    if aug.get("color_jitter"):
        j = aug["color_jitter"]
        t.append(transforms.ColorJitter(brightness=j, contrast=j, saturation=j))
    t += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(t)


# ---------------------------------------------------------------- dataset
def image_root(cfg):
    """Carpeta de imágenes a usar: la versión procesada (preprocesar.py) si existe,
    si no, las imágenes originales."""
    cache = resolve(cfg["paths"]["cache_dir"])
    if (cache / "LISTO.json").exists():
        return cache
    print("Aviso: no hay imágenes procesadas; se leen las originales (más lento). "
          "Corran: python models/modulo2/preprocesar.py")
    return resolve(cfg["paths"]["data_dir"])


class DriverDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root, classes, transform):
        self.paths = df["path"].tolist()
        self.y = [classes.index(c) for c in df["label"]]
        self.data_dir = resolve(root)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.data_dir / self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.y[i]


def split_path(cfg):
    """Archivo de partición: paths.split_file si se define (p. ej. el aleatorio de fuga.py)."""
    custom = cfg["paths"].get("split_file")
    return resolve(custom) if custom else out_dir(cfg, "splits") / "split.csv"


def load_split(cfg) -> pd.DataFrame:
    df = pd.read_csv(split_path(cfg))
    if cfg["_demo"]:
        k = cfg["demo"]["max_per_class"]
        df = (df.groupby(["split", "label"], group_keys=False)
                .apply(lambda g: g.sample(min(len(g), k), random_state=cfg["seed"])))
    return df.reset_index(drop=True)


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)


def make_loaders(cfg, seed: int):
    df = load_split(cfg)
    d = cfg["data"]
    g = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=d["batch_size"], num_workers=d["num_workers"],
              pin_memory=torch.cuda.is_available(), worker_init_fn=_worker_init,
              persistent_workers=d["num_workers"] > 0)   # en Windows evita relanzar procesos cada época
    root = image_root(cfg)
    loaders = {}
    for s in ["train", "val", "test"]:
        tf = train_transform(d["img_size"], d["augment"]) if s == "train" else eval_transform(d["img_size"])
        ds = DriverDataset(df[df.split == s], root, cfg["classes"], tf)
        loaders[s] = DataLoader(ds, shuffle=(s == "train"), generator=g if s == "train" else None, **kw)
    return loaders, df


# ---------------------------------------------------------------- arquitecturas
class SmallCNN(nn.Module):
    """CNN propia: bloques [conv3x3-BN-ReLU] x2 + maxpool, luego pooling global y lineal."""

    def __init__(self, n_classes: int, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers.append(nn.Sequential(
                nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
}


def _pretrained(name: str, pretrained: bool = True):
    fn, w = _BACKBONES[name]
    return fn(weights=w if pretrained else None)


def _head_slot(m: nn.Module):
    """Devuelve (módulo_padre, nombre_atributo, dim_entrada) de la capa de clasificación."""
    if hasattr(m, "fc"):
        return m, "fc", m.fc.in_features
    last = len(m.classifier) - 1
    return m.classifier, str(last), m.classifier[last].in_features


class FineTuneNet(nn.Module):
    def __init__(self, backbone: str, n_classes: int, dropout=0.2, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        self.net = _pretrained(backbone, pretrained)
        parent, attr, dim = _head_slot(self.net)
        setattr(parent, attr, nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_classes)))
        self._head = getattr(parent, attr)

    def forward(self, x):
        return self.net(x)

    def set_backbone_trainable(self, trainable: bool):
        head_ids = {id(p) for p in self._head.parameters()}
        for p in self.net.parameters():
            if id(p) not in head_ids:
                p.requires_grad = trainable


def build_model(kind: str, cfg, pretrained: bool = True) -> nn.Module:
    n = len(cfg["classes"])
    if kind == "scratch":
        m = cfg["model"]["scratch"]
        return SmallCNN(n, tuple(m["channels"]), m["dropout"])
    if kind == "finetune":
        m = cfg["model"]["finetune"]
        return FineTuneNet(m["backbone"], n, m["dropout"], pretrained)
    raise ValueError(kind)


def gradcam_layer(model: nn.Module) -> nn.Module:
    """Última capa convolucional, donde se calcula Grad-CAM."""
    if isinstance(model, SmallCNN):
        return model.features[-1]
    net = model.net
    if hasattr(net, "layer4"):
        return net.layer4[-1]
    return net.features[-1]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- extractor congelado
@torch.no_grad()
def extract_features(paths, cfg, backbone: str, batch_size: int = 128) -> np.ndarray:
    """Vector del penúltimo nivel (antes de la capa de clasificación) de una red preentrenada."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = _pretrained(backbone)
    parent, attr, _ = _head_slot(net)
    setattr(parent, attr, nn.Identity())
    net.eval().to(dev)
    df = pd.DataFrame(dict(path=list(paths), label=cfg["classes"][0]))
    ds = DriverDataset(df, image_root(cfg), cfg["classes"], eval_transform(cfg["data"]["img_size"]))
    dl = DataLoader(ds, batch_size=batch_size, num_workers=cfg["data"]["num_workers"])
    out = []
    for x, _ in dl:
        out.append(net(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out)
