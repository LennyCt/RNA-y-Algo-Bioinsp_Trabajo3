"""Entrena una red (CNN propia o ajuste fino) con una semilla y la evalúa en prueba.

Ejemplos:
  python models/modulo2/train.py --model scratch
  python models/modulo2/train.py --model finetune --set model.finetune.backbone=efficientnet_b0 train.lr=0.0003
  python models/modulo2/train.py --model finetune --demo            # demostración (< 2 min)

Salidas en outputs/runs/<nombre>/:
  historia.csv      pérdida y métricas por época (curvas de aprendizaje)
  metricas.json     métricas de prueba, época de parada temprana, parámetros, tiempo
  pred_val.npz      probabilidades de validación (para elegir el umbral de alerta)
  pred_test.npz     probabilidades de prueba (para evaluar.py y el análisis de alertas)
  modelo.pt         pesos del mejor modelo en validación (si --save-model)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import base_parser, get_device, load_config, out_dir, save_json, set_seed
from metricas import classification_metrics
from nets import build_model, count_params, make_loaders


def make_optimizer(model, kind, cfg):
    t = cfg["train"]
    if kind == "finetune":
        head = {id(p) for p in model._head.parameters()}
        body_p = [p for p in model.parameters() if id(p) not in head]
        groups = [{"params": list(model._head.parameters()), "lr": t["lr"]},
                  {"params": body_p, "lr": t["lr"] * cfg["model"]["finetune"]["backbone_lr_mult"]}]
    else:
        groups = [{"params": list(model.parameters()), "lr": t["lr"]}]
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(groups, momentum=t["momentum"], weight_decay=t["weight_decay"], nesterov=True)
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, ys, loss_sum = [], [], 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        loss_sum += ce(logits.float(), y).item()
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs), loss_sum / len(loader.dataset)


def run(cfg, kind: str, seed: int, run_name: str, save_model: bool = True, verbose: bool = True,
        eval_test: bool = True) -> dict:
    set_seed(seed)
    device = get_device()
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    rdir = out_dir(cfg, "runs", run_name)
    loaders, _ = make_loaders(cfg, seed)
    classes = cfg["classes"]

    model = build_model(kind, cfg).to(device)
    n_params = count_params(model)
    opt = make_optimizer(model, kind, cfg)
    epochs = cfg["train"]["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) \
        if cfg["train"]["scheduler"] == "cosine" else None
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])
    freeze = cfg["model"]["finetune"]["freeze_epochs"] if kind == "finetune" else 0

    hist, best_f1, best_ep, bad = [], -1.0, -1, 0
    best_state = None
    t0 = time.time()
    for ep in range(epochs):
        if kind == "finetune":
            model.set_backbone_trainable(ep >= freeze)
        model.train()
        tl, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(y)
            n += len(y)
        if sched:
            sched.step()
        yv, pv, vl = predict(model, loaders["val"], device, amp)
        m = classification_metrics(yv, pv, classes)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_loss=vl,
                         val_acc=m["accuracy"], val_f1=m["f1_macro"],
                         lr=opt.param_groups[0]["lr"], seg=time.time() - t0))
        if verbose:
            print(f"[{run_name}] ép {ep + 1:02d} train={tl / n:.4f} val={vl:.4f} "
                  f"acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f}")
        if m["f1_macro"] > best_f1:
            best_f1, best_ep, bad = m["f1_macro"], ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["train"]["patience"]:
                if verbose:
                    print(f"Parada temprana en la época {ep + 1} (mejor: {best_ep})")
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(rdir / "historia.csv", index=False)
    base = dict(modelo=kind, semilla=seed, epoca_mejor=best_ep, epocas_corridas=len(hist),
                val_f1_mejor=best_f1, parametros_entrenables=n_params, segundos_entrenamiento=train_time)
    if not eval_test:            # búsqueda de hiperparámetros: nunca se mira la prueba
        save_json(base, rdir / "metricas.json")
        return base
    yv, pv, _ = predict(model, loaders["val"], device, amp)
    np.savez_compressed(rdir / "pred_val.npz", y=yv, prob=pv,
                        paths=np.array(loaders["val"].dataset.paths))
    yt, pt, tloss = predict(model, loaders["test"], device, amp)
    res = classification_metrics(yt, pt, classes)
    res.update(modelo=kind, semilla=seed, epoca_mejor=best_ep, epocas_corridas=len(hist),
               val_f1_mejor=best_f1, test_loss=tloss, parametros_entrenables=n_params,
               segundos_entrenamiento=train_time, demo=cfg["_demo"],
               backbone=cfg["model"]["finetune"]["backbone"] if kind == "finetune" else None)
    save_json(res, rdir / "metricas.json")
    np.savez_compressed(rdir / "pred_test.npz", y=yt, prob=pt,
                        paths=np.array(loaders["test"].dataset.paths))
    if save_model:
        torch.save({"state_dict": best_state, "kind": kind, "classes": classes,
                    "cfg_model": cfg["model"], "img_size": cfg["data"]["img_size"]},
                   rdir / "modelo.pt")
    if verbose:
        print(f"PRUEBA: acc={res['accuracy']:.4f}  F1 macro={res['f1_macro']:.4f}  "
              f"parámetros={n_params:,}  tiempo={train_time:.0f}s  -> {rdir}")
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--name", default=None, help="Nombre de la carpeta de salida")
    p.add_argument("--no-save-model", action="store_true")
    args = p.parse_args()
    cfg = load_config(args)
    seed = cfg["seed"] if args.seed is None else args.seed
    name = args.name or f"{args.model}{'_demo' if cfg['_demo'] else ''}"
    run(cfg, args.model, seed, name, save_model=not args.no_save_model)


if __name__ == "__main__":
    main()
