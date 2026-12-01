"""Preguntas de negocio del Módulo 1 (parámetros en config.yaml -> operacion).

1. Flota: despachos y vehículos por par de rutas y día para los próximos 30 días (pronóstico de
   la mejor red desde el último día observado). Sensibilidad a demanda ±10 % y a cada parámetro.
2. Conductores: en servicio por día y plantilla requerida (jornada, descansos, ausentismo).
3. Valor del pronóstico: en PRUEBA (todos los orígenes rodantes), pasajeros sin atender y
   vehículos-día sobrantes al dimensionar con la media o con el P90, para la mejor red y la mejor
   referencia; costo total según la razón costo(faltante)/costo(sobrante).
4. Temporada alta: vehículos y conductores adicionales frente a una semana normal.

Uso:
  python models/modulo1/negocio.py
  python models/modulo1/negocio.py --set operacion.ocupacion_objetivo=0.9 operacion.cuantil_dimensionamiento=media
  python models/modulo1/negocio.py --red mlp --referencia naive
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import base_parser, load_config, load_table, out_dir, save_json  # noqa: E402
from operacion import despachos, dimensionar, parametros_ruta, plantilla_conductores, vueltas_por_dia  # noqa: E402

COL = {"p90": "p90", "media": "media"}
NOMBRES = {"naive": "Ingenuo estacional", "lineal": "Regresión lineal", "ets": "Holt-Winters",
           "mlp": "MLP", "seq": "Secuencial"}


def clases_rutas(cfg) -> dict:
    r = pd.read_csv(out_dir(cfg, "datos") / "rutas.csv", dtype={"ruta": str})
    return dict(zip(r["ruta"], r["clase_dominante"]))


def elegir_modelos(cfg, red, ref):
    f = out_dir(cfg, "comparacion") / "mejores.json"
    if (red is None or ref is None) and f.exists():
        m = json.loads(f.read_text(encoding="utf-8"))
        red, ref = red or m["red"], ref or m["referencia"]
    return red or "lineal", ref or "naive"


# ------------------------------------------------------------------ 1 y 2. flota y conductores a 30 días
def flota_30_dias(cfg, red, clases, nd, fd):
    pred = load_table(out_dir(cfg, "predicciones") / f"{red}_futuro")
    col = COL[cfg["operacion"]["cuantil_dimensionamiento"]]
    dim = dimensionar(pred, cfg, col, clases=clases)
    dim.to_csv(nd / "flota_30_dias.csv", index=False)
    plantilla = plantilla_conductores(dim, cfg)
    diario = dim.groupby("fecha")[["despachos_ida", "despachos_regreso", "vehiculos", "conductores_en_servicio"]].sum()

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for par, g in dim.groupby("par"):
        ax[0].step(g.fecha, g.vehiculos, where="mid", label=par)
        ax[1].step(g.fecha, g.conductores_en_servicio, where="mid", label=par)
    ax[0].set_ylabel("vehículos")
    ax[1].set_ylabel("conductores en servicio")
    ax[0].set_title(f"Flota y conductores por día — {NOMBRES.get(red, red)}, demanda = {col}; "
                    f"plantilla requerida: {plantilla} conductores", fontsize=9, loc="left")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "m1_flota_30_dias.png", dpi=150)
    plt.close(fig)

    # sensibilidad: demanda ±10 % y cada parámetro ±10 %
    base_vd = dim["vehiculos"].sum()
    filas = [{"escenario": f"demanda x{f}", "vehiculos_dia": float(dimensionar(pred, cfg, col, f, clases)["vehiculos"].sum())}
             for f in cfg["operacion"]["sensibilidad"]]
    tornado = []
    for prm in ["capacidad", "ocupacion", "tiempo_viaje_h", "horas_operacion", "alistamiento_h"]:
        vals = {m: dimensionar(pred, cfg, col, 1.0, clases, {prm: m})["vehiculos"].sum() for m in (0.9, 1.1)}
        tornado.append({"parametro": prm, "menos_10": float(vals[0.9]), "mas_10": float(vals[1.1]),
                        "rango": float(abs(vals[1.1] - vals[0.9]))})
    tornado = pd.DataFrame(tornado).sort_values("rango")
    tornado.to_csv(nd / "sensibilidad_parametros.csv", index=False)
    pd.DataFrame(filas).to_csv(nd / "sensibilidad_demanda.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(tornado))
    ax.barh(y, tornado["menos_10"] - base_vd, color="C0", label="parámetro -10 %")
    ax.barh(y, tornado["mas_10"] - base_vd, color="C3", label="parámetro +10 %")
    ax.set_yticks(y)
    ax.set_yticklabels(tornado["parametro"])
    ax.axvline(0, color="k", lw=0.8)
    txt = ", ".join(f"{f['escenario']}: {f['vehiculos_dia'] - base_vd:+.0f}" for f in filas)
    ax.set_xlabel(f"cambio en vehículos-día (30 días; base = {base_vd:.0f})\n{txt}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "m1_sensibilidad.png", dpi=150)
    plt.close(fig)
    return {"modelo": red, "demanda_usada": col, "vehiculos_dia_30d": float(base_vd),
            "vehiculos_max_dia": float(diario["vehiculos"].max()), "vehiculos_promedio_dia": float(diario["vehiculos"].mean()),
            "despachos_30d": float(diario[["despachos_ida", "despachos_regreso"]].sum().sum()),
            "conductores_en_servicio_max": float(diario["conductores_en_servicio"].max()),
            "plantilla_conductores": plantilla,
            "sensibilidad_demanda": filas,
            "parametro_mas_influyente": tornado.iloc[-1]["parametro"]}


# ------------------------------------------------------------------ 3. valor del pronóstico
def costos_prueba(cfg, modelo, clases) -> pd.DataFrame:
    """Por ruta/origen/día: pasajeros sin atender y vehículos-día sobrantes con media y P90."""
    p = load_table(out_dir(cfg, "predicciones") / f"{modelo}_test")
    p = p[p["valido"] == 1]
    filas = []
    for rt, g in p.groupby("ruta"):
        prm = parametros_ruta(cfg, rt, clases.get(rt))
        v = vueltas_por_dia(prm)
        veh_real = np.ceil(despachos(g["y"], prm) / v)
        for opcion in ("media", "p90"):
            des = despachos(g[opcion], prm)
            ofertados = des * prm["capacidad"]
            veh = np.ceil(des / v)
            filas.append({"modelo": modelo, "ruta": rt, "opcion": opcion,
                          "pasajeros_sin_atender": float(np.maximum(g["y"] - ofertados, 0).sum()),
                          "vehiculos_dia_sobrantes": float(np.maximum(veh - veh_real, 0).sum()),
                          "vehiculos_dia_faltantes": float(np.maximum(veh_real - veh, 0).sum()),
                          "pasajeros_reales": float(g["y"].sum()),
                          "n_origenes": int(g["origen_fecha"].nunique())})
    return pd.DataFrame(filas)


def valor_pronostico(cfg, red, ref, clases, nd, fd):
    c = pd.concat([costos_prueba(cfg, m, clases) for m in dict.fromkeys([red, ref])])
    t = c.groupby(["modelo", "opcion"])[["pasajeros_sin_atender", "vehiculos_dia_sobrantes",
                                         "vehiculos_dia_faltantes", "pasajeros_reales"]].sum()
    n_org = c.groupby("modelo")["n_origenes"].max()
    t = t.div(n_org, level="modelo", axis=0).reset_index()          # por plan de 30 días
    t["pct_sin_atender"] = 100 * t["pasajeros_sin_atender"] / t["pasajeros_reales"]
    t.to_csv(nd / "valor_pronostico.csv", index=False)

    costos = cfg["operacion"]["costos"]
    razones = np.logspace(-3, 1, 60)                                  # costo pasajero / costo vehículo-día
    fig, ax = plt.subplots(figsize=(8, 4))
    for (m, o), g in t.groupby(["modelo", "opcion"]):
        costo = g["pasajeros_sin_atender"].iloc[0] * razones + g["vehiculos_dia_sobrantes"].iloc[0]
        ax.plot(razones, costo, ls="-" if o == "p90" else "--", label=f"{NOMBRES.get(m, m)} — {o}")
    actual = costos["pasajero_no_atendido"] / costos["vehiculo_dia_sobrante"]
    ax.axvline(actual, color="0.4", ls=":", label=f"razón del config = {actual:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("costo de un pasajero sin atender / costo de un vehículo-día sobrante")
    ax.set_ylabel("costo por plan de 30 días\n(en vehículos-día equivalentes)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "m1_valor_pronostico.png", dpi=150)
    plt.close(fig)

    t["costo_config"] = t["pasajeros_sin_atender"] * costos["pasajero_no_atendido"] + \
        t["vehiculos_dia_sobrantes"] * costos["vehiculo_dia_sobrante"]
    mejor = t.loc[t["costo_config"].idxmin()]
    return {"por_plan_30_dias": t.round(2).to_dict(orient="records"),
            "mejor_con_costos_config": f"{mejor['modelo']} / {mejor['opcion']}",
            "nota": "Con costos asimétricos el cuantil óptimo es c_falta / (c_falta + c_sobra) (problema del vendedor de periódicos)."}


# ------------------------------------------------------------------ 4. temporada alta
def temporada_alta(cfg, red, clases, nd):
    from evaluar import origen_temporada
    cal = pd.read_csv(out_dir(cfg, "datos") / "calendario.csv", parse_dates=["fecha"]).set_index("fecha")
    p = load_table(out_dir(cfg, "predicciones") / f"{red}_test")
    o = origen_temporada(cal, p)
    q = p[p.origen_fecha == o]
    col = COL[cfg["operacion"]["cuantil_dimensionamiento"]]
    dim = dimensionar(q, cfg, col, clases=clases)
    dim["temporada_alta"] = cal.reindex(dim["fecha"])["temporada_alta"].to_numpy()
    dia = dim.groupby("fecha").agg(vehiculos=("vehiculos", "sum"), conductores=("conductores_en_servicio", "sum"),
                                   temporada_alta=("temporada_alta", "max"))
    normal, pico = dia[dia.temporada_alta == 0], dia[dia.temporada_alta == 1]
    if pico.empty or normal.empty:
        return {"nota": "la ventana elegida no tiene días de temporada alta y normales a la vez"}
    dias_ta_anio = float(cal["temporada_alta"].groupby(cal.index.year).sum().median())
    dia.to_csv(nd / "temporada_alta.csv")
    res = {"origen": str(o.date()), "dias_temporada": [str(d.date()) for d in pico.index],
           "vehiculos_dia_normal_promedio": float(normal["vehiculos"].mean()),
           "vehiculos_dia_pico_max": float(pico["vehiculos"].max()),
           "vehiculos_adicionales": float(pico["vehiculos"].max() - normal["vehiculos"].mean()),
           "conductores_dia_normal_promedio": float(normal["conductores"].mean()),
           "conductores_adicionales": float(pico["conductores"].max() - normal["conductores"].mean()),
           "dias_temporada_alta_por_anio": dias_ta_anio}
    frac = dias_ta_anio / 365
    res["recomendacion_heuristica"] = (
        f"Los días de temporada alta son ~{100 * frac:.0f} % del año: un vehículo comprado solo para el pico "
        "quedaría ocioso el resto del tiempo. Flota propia para la demanda base (P90 de semana normal) y "
        "arriendo o convenios con otras empresas para el excedente del pico, salvo que el costo anual de "
        "arrendar supere el costo de capital del vehículo propio. Comparen con costos reales.")
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--red", default=None)
    p.add_argument("--referencia", default=None)
    args = p.parse_args()
    cfg = load_config(args)
    nd, fd = out_dir(cfg, "negocio"), out_dir(cfg, "figures")
    red, ref = elegir_modelos(cfg, args.red, args.referencia)
    clases = clases_rutas(cfg)
    print(f"Red: {red} | referencia: {ref}")
    res = {"flota_y_conductores": flota_30_dias(cfg, red, clases, nd, fd),
           "valor_pronostico": valor_pronostico(cfg, red, ref, clases, nd, fd),
           "temporada_alta": temporada_alta(cfg, red, clases, nd),
           "parametros": cfg["operacion"]}
    save_json(res, nd / "resumen.json")
    f = res["flota_y_conductores"]
    print(f"\n30 días ({f['demanda_usada']}): {f['vehiculos_dia_30d']:.0f} vehículos-día, máximo "
          f"{f['vehiculos_max_dia']:.0f} vehículos en un día, plantilla de {f['plantilla_conductores']} conductores.")
    print(f"Sensibilidad demanda: {f['sensibilidad_demanda']} | parámetro más influyente: {f['parametro_mas_influyente']}")
    print("\nValor del pronóstico (por plan de 30 días):")
    print(pd.DataFrame(res["valor_pronostico"]["por_plan_30_dias"]).to_string(index=False))
    print(f"Mejor con los costos del config: {res['valor_pronostico']['mejor_con_costos_config']}")
    print("\nTemporada alta:", json.dumps(res["temporada_alta"], ensure_ascii=False, indent=1))
    print(f"\nResultados en {nd}")


if __name__ == "__main__":
    main()
