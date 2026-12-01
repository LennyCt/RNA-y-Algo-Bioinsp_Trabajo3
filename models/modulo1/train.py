"""Entrena una red (mlp o seq) con parada temprana y la evalúa con origen rodante en prueba.

Un modelo global (todas las rutas, con embedding de ruta) o uno por ruta (modelo.global=false).
Guarda en outputs/runs/<tag>/: modelo.pt, historia.csv (curvas de aprendizaje), metricas.json,
metricas_test_por_ruta.csv, error_por_h.csv, arquitectura.txt; y en outputs/predicciones/
<tag>_{val,test,futuro} (pronóstico puntual y P90).

Uso:
  python models/modulo1/train.py --model mlp
  python models/modulo1/train.py --model seq --set modelo.seq.tipo=lstm perdida.puntual=negbin
  python models/modulo1/train.py --model seq --config models/modulo1/outputs/search/seq/mejor_config.yaml
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch

from common import base_parser, get_device, load_config, out_dir, save_json, save_table, set_seed
from metricas import evaluar, resumen_plano
from nets import construir_red, n_parametros, perdida
from ventanas import Datos, a_largo, cargar_datos, describir_particion, lote

CLAVES = ("hist", "hist_cal", "fut_cal", "r", "s", "y", "m")


def _tensores(b: dict, device, r_local: bool) -> dict:
    t = {}
    for k in CLAVES:
        if k not in b:
            continue
        v = b[k]
        if k == "r":
            v = np.zeros_like(v) if r_local else v
            t[k] = torch.as_tensor(v, dtype=torch.long, device=device)
        else:
            t[k] = torch.as_tensor(np.asarray(v, dtype=np.float32), device=device)
    return t


def _forward(model, t: dict, idx=None):
    sel = (lambda x: x) if idx is None else (lambda x: x[idx])
    return model(sel(t["hist"]), sel(t["hist_cal"]), sel(t["fut_cal"]), sel(t["r"]), sel(t["s"]))


@torch.no_grad()
def predecir(model, t: dict, bs: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = t["hist"].shape[0]
    mus, qs = [], []
    for a in range(0, n, bs):
        idx = torch.arange(a, min(n, a + bs), device=t["hist"].device)
        mu, q, _ = _forward(model, t, idx)
        mus.append(mu.cpu().numpy())
        qs.append(q.cpu().numpy())
    return np.concatenate(mus), np.concatenate(qs)


@torch.no_grad()
def _perdida_eval(model, t: dict, cfg: dict, bs: int = 4096) -> float:
    model.eval()
    n, tot, peso = t["hist"].shape[0], 0.0, 0.0
    for a in range(0, n, bs):
        idx = torch.arange(a, min(n, a + bs), device=t["hist"].device)
        mu, q, al = _forward(model, t, idx)
        w = float(t["m"][idx].sum())
        tot += float(perdida(mu, q, al, t["y"][idx], t["m"][idx], t["s"][idx], cfg)) * w
        peso += w
    return tot / max(peso, 1.0)


def _optimizador(model, tc: dict):
    params = model.parameters()
    if tc["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    if tc["optimizer"] == "adam":
        return torch.optim.Adam(params, lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    if tc["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=float(tc["lr"]), momentum=float(tc["momentum"]),
                               weight_decay=float(tc["weight_decay"]), nesterov=True)
    raise ValueError(tc["optimizer"])


def entrenar(cfg: dict, D: Datos, familia: str, rutas_idx, seed: int, verbose: bool = True):
    """Entrena una red sobre las rutas `rutas_idx` (None = todas). Devuelve (modelo, historia, época_mejor)."""
    set_seed(seed)
    device = get_device()
    r_local = rutas_idx is not None
    R_modelo = 1 if r_local else D.R
    t_tr = _tensores(lote(D, "train", rutas_idx), device, r_local)
    t_va = _tensores(lote(D, "val", rutas_idx), device, r_local)
    model = construir_red(familia, D.L, D.k, D.H, R_modelo, cfg).to(device)
    tc = cfg["train"]
    opt = _optimizador(model, tc)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, bs = t_tr["hist"].shape[0], int(tc["batch_size"])
    mejor, estado, epoca_mejor, sin_mejora, hist = np.inf, None, 0, 0, []
    for ep in range(1, int(tc["epochs"]) + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        acum, pesos = 0.0, 0.0
        for a in range(0, n, bs):
            idx = perm[a:a + bs]
            mu, q, al = _forward(model, t_tr, idx)
            loss = perdida(mu, q, al, t_tr["y"][idx], t_tr["m"][idx], t_tr["s"][idx], cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tc.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            opt.step()
            acum += float(loss) * len(idx)
            pesos += len(idx)
        l_tr, l_va = acum / pesos, _perdida_eval(model, t_va, cfg)
        mu_va, _ = predecir(model, t_va)
        mae_va = float((np.abs(mu_va - t_va["y"].cpu().numpy()) * t_va["m"].cpu().numpy()).sum()
                       / max(1.0, float(t_va["m"].sum())))
        hist.append({"epoca": ep, "perdida_train": l_tr, "perdida_val": l_va, "MAE_val": mae_va})
        if l_va < mejor - 1e-6:
            mejor, estado, epoca_mejor, sin_mejora = l_va, copy.deepcopy(model.state_dict()), ep, 0
        else:
            sin_mejora += 1
        if verbose and (ep == 1 or ep % 10 == 0):
            print(f"   época {ep:3d}  train={l_tr:.4f}  val={l_va:.4f}  MAE_val={mae_va:.1f}")
        if not np.isfinite(l_va) or sin_mejora >= int(tc["patience"]):
            break
    if estado is not None:
        model.load_state_dict(estado)
    return model, pd.DataFrame(hist), epoca_mejor


def run(cfg: dict, familia: str, seed: int, tag: str, save_model: bool = True, verbose: bool = True,
        guardar_predicciones: bool | None = None) -> dict:
    t0 = time.time()
    guardar_predicciones = save_model if guardar_predicciones is None else guardar_predicciones
    D = cargar_datos(cfg)
    device = get_device()
    grupos = [None] if cfg["modelo"]["global"] else [[r] for r in range(D.R)]
    modelos, historias, epocas = [], [], []
    preds = {s: [] for s in ("val", "test", "futuro")}
    for g in grupos:
        if verbose:
            print(f"Entrenando {familia} ({'global' if g is None else D.rutas[g[0]]}) en {device} ...")
        model, h, ep = entrenar(cfg, D, familia, g, seed, verbose)
        modelos.append(model)
        historias.append(h.assign(grupo="global" if g is None else D.rutas[g[0]]))
        epocas.append(ep)
        for split in preds:
            b = lote(D, split, g)
            mu, q = predecir(model, _tensores(b, device, g is not None))
            preds[split].append(a_largo(D, b, mu, q, tag.split("/")[0]))
    preds = {s: pd.concat(v, ignore_index=True) for s, v in preds.items()}
    seg = time.time() - t0

    tau = cfg["perdida"]["cuantil"]
    esc = dict(zip(D.rutas, D.escala_mase))
    mv, mt = evaluar(preds["val"], esc, tau), evaluar(preds["test"], esc, tau)
    rd = out_dir(cfg, "runs", tag)
    historia = pd.concat(historias, ignore_index=True)
    historia.to_csv(rd / "historia.csv", index=False)
    mt["por_ruta"].to_csv(rd / "metricas_test_por_ruta.csv", index=False)
    mt["por_h"].to_csv(rd / "error_por_h.csv", index=False)
    npar = sum(n_parametros(m) for m in modelos)
    res = {"modelo": familia, "tag": tag, "semilla": seed, "val": resumen_plano(mv), "test": resumen_plano(mt),
           "epoca_mejor": int(np.mean(epocas)), "segundos_entrenamiento": seg, "parametros_entrenables": npar,
           "global": bool(cfg["modelo"]["global"]), "perdida": cfg["perdida"]["puntual"],
           "particion": describir_particion(D), "rutas": D.rutas}
    save_json(res, rd / "metricas.json")
    if guardar_predicciones:
        for split, df in preds.items():
            save_table(df, out_dir(cfg, "predicciones") / f"{tag.replace('/', '_')}_{split}")
    if save_model:
        (rd / "arquitectura.txt").write_text(
            f"{modelos[0]}\n\nParámetros entrenables: {npar:,}\n", encoding="utf-8")
        torch.save({"familia": familia, "cfg": cfg, "rutas": D.rutas, "escala": D.escala, "L": D.L, "H": D.H,
                    "cal_nombres": D.cal_nombres, "global": bool(cfg["modelo"]["global"]),
                    "state_dicts": [m.state_dict() for m in modelos]}, rd / "modelo.pt")
    if verbose:
        print(f"{tag}: val MASE={res['val']['MASE']:.3f} | test MASE={res['test']['MASE']:.3f} "
              f"MAE={res['test']['MAE']:.1f} cobertura P90={res['test']['cobertura']:.2f} | "
              f"{npar:,} parámetros, época {res['epoca_mejor']}, {seg:.0f}s")
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["mlp", "seq"], required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default=None, help="Carpeta de salida (por defecto el nombre del modelo)")
    args = p.parse_args()
    cfg = load_config(args)
    seed = cfg["seed"] if args.seed is None else args.seed
    run(cfg, args.model, seed, args.tag or args.model)


if __name__ == "__main__":
    main()
