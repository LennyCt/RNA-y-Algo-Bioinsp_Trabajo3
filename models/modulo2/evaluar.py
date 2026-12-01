"""Evaluación detallada de una corrida ya entrenada (no reentrena).

Genera en outputs/figures/ (prefijo = nombre de la corrida):
  *_matriz_confusion.png, *_curvas.png (si hay historia), *_aciertos.png, *_errores.png,
  *_alertas.png, *_gradcam.png (si hay modelo.pt)
y en la carpeta de la corrida: reporte_clases.csv, alertas.csv, errores.csv

Uso:
  python models/modulo2/evaluar.py --run finetune
  python models/modulo2/evaluar.py --run finetune --set alert.threshold=0.3 alert.cost_missed=10
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import base_parser, load_config, out_dir, resolve
from metricas import alert_table, classification_metrics


def grid(paths, titles, data_dir, fname, ncol=5):
    n = len(paths)
    if n == 0:
        return
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.9 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, p, t in zip(axes.flat, paths, titles):
        with Image.open(data_dir / p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(t, fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--run", required=True, help="Carpeta dentro de outputs/runs/")
    p.add_argument("--n-ejemplos", type=int, default=10)
    args = p.parse_args()
    cfg = load_config(args)
    classes, a = cfg["classes"], cfg["alert"]
    rdir = out_dir(cfg, "runs", args.run)
    figs = out_dir(cfg, "figures")
    pre = "m2_" + args.run.replace("/", "_")
    data_dir = resolve(cfg["paths"]["data_dir"])

    z = np.load(rdir / "pred_test.npz", allow_pickle=True)
    y, prob, paths = z["y"], z["prob"], z["paths"]
    pred = prob.argmax(1)
    m = classification_metrics(y, prob, classes)
    print(f"Exactitud={m['accuracy']:.4f}  F1 macro={m['f1_macro']:.4f}")
    rep = pd.DataFrame(m["por_clase"]).T
    rep.to_csv(rdir / "reporte_clases.csv")
    print(rep.round(3))

    # Matriz de confusión
    cm = np.array(m["matriz_confusion"])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase real")
    ax.set_title(f"Matriz de confusión (prueba) — {args.run}")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figs / f"{pre}_matriz_confusion.png", dpi=150)
    plt.close(fig)

    # Curvas de aprendizaje
    hfile = rdir / "historia.csv"
    if hfile.exists():
        h = pd.read_csv(hfile)
        met = json.loads((rdir / "metricas.json").read_text(encoding="utf-8"))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(h.epoch, h.train_loss, label="entrenamiento")
        ax[0].plot(h.epoch, h.val_loss, label="validación")
        ax[0].set_ylabel("Entropía cruzada")
        ax[1].plot(h.epoch, h.val_f1, label="F1 macro validación", color="C2")
        for axx in ax:
            axx.axvline(met["epoca_mejor"], color="red", ls="--", label="mejor época (parada temprana)")
            axx.set_xlabel("Época")
            axx.legend()
        fig.suptitle(f"Curvas de aprendizaje — {args.run}")
        fig.tight_layout()
        fig.savefig(figs / f"{pre}_curvas.png", dpi=150)
        plt.close(fig)

    # Aciertos y errores
    rng = np.random.default_rng(cfg["seed"])
    ok, bad = np.nonzero(pred == y)[0], np.nonzero(pred != y)[0]
    k = args.n_ejemplos
    sel_ok = rng.choice(ok, size=min(k, len(ok)), replace=False)
    sel_bad = bad[np.argsort(-prob[bad].max(1))][:k]   # errores más "seguros" primero
    tit = lambda i: f"real: {classes[y[i]]}\npred: {classes[pred[i]]} ({prob[i].max():.2f})"
    grid(paths[sel_ok], [tit(i) for i in sel_ok], data_dir, figs / f"{pre}_aciertos.png")
    grid(paths[sel_bad], [tit(i) for i in sel_bad], data_dir, figs / f"{pre}_errores.png")
    pd.DataFrame(dict(path=paths[bad], real=np.array(classes)[y[bad]],
                      pred=np.array(classes)[pred[bad]], confianza=prob[bad].max(1))) \
        .sort_values("confianza", ascending=False).to_csv(rdir / "errores.csv", index=False)

    # Política de alertas
    tab = pd.DataFrame(alert_table(y, prob, classes, a["no_alert_classes"],
                                   cost_fa=a["cost_false_alarm"], cost_miss=a["cost_missed"]))
    tab.to_csv(rdir / "alertas.csv", index=False)
    best = tab.loc[tab.costo_x1000.idxmin()]
    print(f"\nSin alerta = {a['no_alert_classes']}. Costo FA={a['cost_false_alarm']}, "
          f"costo no detectada={a['cost_missed']}")
    print(tab.round(3).to_string(index=False))
    print(f"Umbral de mínimo costo: {best.umbral:.2f}")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(tab.umbral, tab.falsas_alarmas_x1000, "o-", label="falsas alarmas")
    ax.plot(tab.umbral, tab.no_detectadas_x1000, "s-", label="distracciones no detectadas")
    ax.plot(tab.umbral, tab.costo_x1000 / (a["cost_false_alarm"] + a["cost_missed"]), ":",
            color="gray", label="costo relativo (escalado)")
    ax.axvline(best.umbral, color="red", ls="--", label=f"umbral de mínimo costo = {best.umbral:.2f}")
    ax.set_xlabel("Umbral sobre P(alerta)")
    ax.set_ylabel("Por cada 1.000 imágenes")
    ax.set_title("Falsas alarmas y distracciones no detectadas según el umbral")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / f"{pre}_alertas.png", dpi=150)
    plt.close(fig)

    # Grad-CAM sobre aciertos y errores
    ck = rdir / "modelo.pt"
    if ck.exists():
        from inferencia import load_model, overlay, predict_image
        model, _, size, dev = load_model(ck)
        sel = list(sel_ok[:5]) + list(sel_bad[:5])
        fig, axes = plt.subplots(2, 5, figsize=(14, 6.4))
        for ax, i in zip(axes.flat, sel):
            with Image.open(data_dir / paths[i]) as img:
                _, cam = predict_image(model, img, size, dev)
                ax.imshow(overlay(img, cam))
            ax.set_title(("ACIERTO " if pred[i] == y[i] else "ERROR ") + tit(i), fontsize=7)
            ax.axis("off")
        fig.suptitle(f"Grad-CAM (clase predicha) — {args.run}. Fila 1: aciertos; fila 2: errores")
        fig.tight_layout()
        fig.savefig(figs / f"{pre}_gradcam.png", dpi=120)
        plt.close(fig)
    print(f"\nFiguras en {figs}")


if __name__ == "__main__":
    main()
