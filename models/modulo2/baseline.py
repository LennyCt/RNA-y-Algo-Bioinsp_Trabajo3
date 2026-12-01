"""Modelo de referencia: regresión logística multinomial sobre características de una
red preentrenada congelada. C se elige en validación (la rejilla probada se reporta
como presupuesto de búsqueda).

Uso:
  python models/modulo2/baseline.py
  python models/modulo2/baseline.py --set model.baseline.backbone=efficientnet_b0
  python models/modulo2/baseline.py --demo
"""
from __future__ import annotations

import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import base_parser, load_config, out_dir, save_json, set_seed
from metricas import classification_metrics
from nets import extract_features, load_split

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    set_seed(cfg["seed"])
    bcfg, classes = cfg["model"]["baseline"], cfg["classes"]
    df = load_split(cfg)
    name = f"baseline_{bcfg['backbone']}{'_demo' if cfg['_demo'] else ''}"
    rdir = out_dir(cfg, "runs", name)

    t0 = time.time()
    cache = out_dir(cfg, "features") / f"{bcfg['backbone']}_{cfg['data']['img_size']}{'_demo' if cfg['_demo'] else ''}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        feats = dict(z["feats"].item())
    else:
        feats = {s: extract_features(df[df.split == s].path, cfg, bcfg["backbone"])
                 for s in ["train", "val", "test"]}
        np.savez_compressed(cache, feats=np.array(feats, dtype=object))
    t_feat = time.time() - t0
    y = {s: np.array([classes.index(c) for c in df[df.split == s].label]) for s in feats}

    t1 = time.time()
    search = []
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, max_iter=bcfg["max_iter"], random_state=cfg["seed"]))
        clf.fit(feats["train"], y["train"])
        m = classification_metrics(y["val"], clf.predict_proba(feats["val"]), classes)
        search.append(dict(C=C, val_f1=m["f1_macro"], val_acc=m["accuracy"]))
        print(f"C={C:<6} val F1 macro={m['f1_macro']:.4f}")
    best = max(search, key=lambda r: r["val_f1"])
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=best["C"], max_iter=bcfg["max_iter"], random_state=cfg["seed"]))
    clf.fit(feats["train"], y["train"])
    t_fit = time.time() - t1

    prob = clf.predict_proba(feats["test"])
    res = classification_metrics(y["test"], prob, classes)
    lr = clf[-1]
    res.update(modelo="baseline", backbone=bcfg["backbone"], C=best["C"], busqueda=search,
               configuraciones_probadas=len(C_GRID),
               parametros_entrenables=int(lr.coef_.size + lr.intercept_.size),
               segundos_features=t_feat, segundos_entrenamiento=t_fit, demo=cfg["_demo"])
    save_json(res, rdir / "metricas.json")
    np.savez_compressed(rdir / "pred_test.npz", y=y["test"], prob=prob,
                        paths=df[df.split == "test"].path.to_numpy())
    joblib.dump(clf, rdir / "modelo.joblib")
    print(f"PRUEBA: acc={res['accuracy']:.4f}  F1 macro={res['f1_macro']:.4f}  C={best['C']}  -> {rdir}")


if __name__ == "__main__":
    main()
