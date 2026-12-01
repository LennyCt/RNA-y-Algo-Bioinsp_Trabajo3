"""Carga de un modelo guardado, predicción sobre una imagen y Grad-CAM.
Lo usan evaluate.py y la aplicación web (no reentrena nada).

Grad-CAM (Selvaraju et al., 2017): para la clase c, los pesos de cada mapa de activación
A^k de la última capa convolucional son alpha_k = promedio espacial de dy^c/dA^k, y el mapa
es ReLU(sum_k alpha_k A^k), reescalado al tamaño de la imagen.

Uso por línea de comandos:
  python models/modulo2/inferencia.py --checkpoint models/modulo2/outputs/runs/finetune/modelo.pt --image foto.jpg
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nets import build_model, eval_transform, gradcam_layer


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = {"classes": ck["classes"], "model": ck["cfg_model"]}
    model = build_model(ck["kind"], cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)
    return model, ck["classes"], ck["img_size"], device


def gradcam(model, x: torch.Tensor, target: int | None = None):
    """Devuelve (probabilidades, mapa Grad-CAM normalizado en [0,1] de tamaño HxW de x)."""
    layer = gradcam_layer(model)
    store = {}
    def fwd_hook(module, inputs, output):
        store["a"] = output
        output.register_hook(lambda grad: store.__setitem__("g", grad))

    h1 = layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            prob = torch.softmax(logits, 1)
            t = int(prob.argmax(1)) if target is None else target
            logits[0, t].backward()
    finally:
        h1.remove()
    a, g = store["a"].detach(), store["g"].detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return prob[0].detach().cpu().numpy(), cam.cpu().numpy()


def predict_image(model, img: Image.Image, img_size: int, device, target=None):
    x = eval_transform(img_size)(img.convert("RGB")).unsqueeze(0).to(device)
    return gradcam(model, x, target)


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    import matplotlib.cm as cm
    base = img.convert("RGB").resize(cam.shape[::-1])
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    out = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * heat
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="gradcam.png")
    a = p.parse_args()
    model, classes, size, dev = load_model(a.checkpoint)
    img = Image.open(a.image)
    prob, cam = predict_image(model, img, size, dev)
    for c, pr in sorted(zip(classes, prob), key=lambda t: -t[1]):
        print(f"{c:<18} {pr:.3f}")
    overlay(img, cam).save(a.out)
    print("Mapa guardado en", a.out)


if __name__ == "__main__":
    main()
