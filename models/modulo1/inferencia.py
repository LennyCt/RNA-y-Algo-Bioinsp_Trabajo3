"""Pronóstico a 30 días con un modelo GUARDADO (sin reentrenar) y dimensionamiento. Lo usa la app.

Uso:
  python models/modulo1/inferencia.py --run seq --ruta 11001-05001
  python models/modulo1/inferencia.py --run seq --ruta 11001-05001 --set operacion.ocupacion_objetivo=0.9 --columna media

Desde Python (app):
  from inferencia import cargar_modelo, pronosticar
  m = cargar_modelo("seq")
  pred = pronosticar(m)                       # todas las rutas: ruta, fecha, media, p90
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from common import base_parser, get_device, load_config, out_dir
from nets import construir_red
from train import _tensores, predecir
from ventanas import a_largo, cargar_datos, lote


def cargar_modelo(run: str, cfg_actual: dict | None = None) -> dict:
    """Carga outputs/runs/<run>/modelo.pt. cfg_actual solo se usa para ubicar out_dir."""
    from common import MODULE_DIR, resolve
    base = resolve(cfg_actual["paths"]["out_dir"]) if cfg_actual else MODULE_DIR / "outputs"
    path = base / "runs" / run / "modelo.pt"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}: entrenen con train.py --model {run}")
    device = get_device()
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    if cfg_actual:
        cfg["paths"]["out_dir"] = cfg_actual["paths"]["out_dir"]
    D = cargar_datos(cfg)
    if D.rutas != ck["rutas"]:
        raise ValueError(f"Las rutas de los datos {D.rutas} no coinciden con las del modelo {ck['rutas']}")
    D.escala = np.asarray(ck["escala"], dtype=float)          # misma escala que en el entrenamiento
    k = len(ck["cal_nombres"])
    modelos = []
    for sd in ck["state_dicts"]:
        R = D.R if ck["global"] else 1
        m = construir_red(ck["familia"], ck["L"], k, ck["H"], R, cfg).to(device)
        m.load_state_dict(sd)
        m.eval()
        modelos.append(m)
    return {"ck": ck, "cfg": cfg, "D": D, "modelos": modelos, "device": device, "run": run}


def pronosticar(m: dict, split: str = "futuro") -> pd.DataFrame:
    D, out = m["D"], []
    grupos = [None] if m["ck"]["global"] else [[r] for r in range(D.R)]
    for g, modelo in zip(grupos, m["modelos"]):
        b = lote(D, split, g)
        mu, q = predecir(modelo, _tensores(b, m["device"], g is not None))
        out.append(a_largo(D, b, mu, q, m["run"]))
    return pd.concat(out, ignore_index=True)


def main():
    from operacion import dimensionar, plantilla_conductores
    p = base_parser(__doc__)
    p.add_argument("--run", default="seq")
    p.add_argument("--ruta", default=None)
    p.add_argument("--columna", choices=["media", "p90"], default=None)
    args = p.parse_args()
    cfg = load_config(args)
    m = cargar_modelo(args.run, cfg)
    pred = pronosticar(m)
    if args.ruta:
        from common import ruta_inversa
        pred = pred[pred.ruta.isin([args.ruta, ruta_inversa(args.ruta)])]
    col = args.columna or ("p90" if cfg["operacion"]["cuantil_dimensionamiento"] == "p90" else "media")
    clases = pd.read_csv(out_dir(cfg, "datos") / "rutas.csv", dtype={"ruta": str}).set_index("ruta")["clase_dominante"].to_dict()
    dim = dimensionar(pred, cfg, col, clases=clases)
    print(pred[["ruta", "fecha", "media", "p90"]].round(1).to_string(index=False))
    print(dim[["par", "fecha", "despachos_ida", "despachos_regreso", "vehiculos", "conductores_en_servicio"]].to_string(index=False))
    print(f"Plantilla de conductores: {plantilla_conductores(dim, cfg)}")


if __name__ == "__main__":
    main()
