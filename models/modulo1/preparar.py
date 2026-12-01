"""Construcción de las series: pasajeros por ruta y por día.

1. Lee el conjunto crudo (Superintendencia de Transporte, datos.gov.co id eh75-8ah6).
2. Reporta registros, variables, periodo, terminales y rutas.
3. Detecta inconsistencias por registro (duplicados exactos, pasajeros en cero, origen = destino,
   pasajeros por despacho mayores que la capacidad de la clase, origen distinto de la terminal, ...).
4. Selecciona las rutas (automático o lista del config) y su sentido de regreso.
5. Construye la serie diaria: días sin registro de la ruta = 0 si la terminal de origen reportó
   otras rutas ese día; si la terminal no reportó nada, o reportó menos de
   `datos.umbral_reporte_parcial` x su mediana diaria de registros, es una falla de reporte (se
   imputa con la mediana del mismo día de la semana en las 4 semanas previas y se marca para
   excluirla de la pérdida y de las métricas).
6. Marca días atípicos (MAD sobre log1p frente a la mediana móvil).

Salidas en outputs/datos/: series_diarias, rutas.csv, calendario.csv, anomalias_resumen.csv,
anomalias_ejemplos.csv, capacidad_por_clase.csv, resumen_datos.json.

Uso:
  python models/modulo1/preparar.py
  python models/modulo1/preparar.py --set seleccion.n_rutas=8 datos.duplicados=conservar
  python models/modulo1/preparar.py --set "seleccion.rutas=[11001-05001,05001-11001]"
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from calendario import construir_calendario
from common import (base_parser, load_config, out_dir, resolve, ruta_id, ruta_inversa,
                    save_json, save_table)

COLS = ["terminal", "clase_vehiculo", "nivel_servicio", "municipio_origen_ruta",
        "municipio_destino_ruta", "fecha_despacho", "hora_despacho", "tipo_despacho",
        "despachos", "pasajeros"]


# ------------------------------------------------------------------ lectura
def leer_crudo(path) -> pd.DataFrame:
    path = resolve(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}.\nDescarguen el conjunto con:\n"
            f"  python models/modulo1/descargar_datos.py --out {path}")
    if path.suffix == ".parquet":
        df = pd.read_parquet(path).astype(str)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    faltan = [c for c in COLS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas {faltan}. Columnas del archivo: {list(df.columns)}")
    return df


def leer_divipola(path) -> dict[str, str]:
    if not path:
        return {}
    path = resolve(path)
    if not path.exists():
        print(f"(DIVIPOLA no encontrada en {path}: se usarán solo los códigos)")
        return {}
    dv = pd.read_csv(path, dtype=str)
    if not {"cod_mpio", "nombre_mpio"} <= set(dv.columns):
        print("ATENCIÓN: la tabla DIVIPOLA debe tener columnas cod_mpio y nombre_mpio; se ignora.")
        return {}
    dv["cod_mpio"] = dv["cod_mpio"].str.strip().str.zfill(5)
    nombre = dv["nombre_mpio"].str.strip()
    if "nombre_dpto" in dv.columns:
        nombre = nombre + " (" + dv["nombre_dpto"].str.strip() + ")"
    return dict(zip(dv["cod_mpio"], nombre))


# ------------------------------------------------------------------ limpieza por registro
def limpiar(df: pd.DataFrame, cfg: dict, divipola: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dcfg, cap = cfg["datos"], cfg["operacion"]["capacidad"]
    n0 = len(df)
    d = df[COLS].copy()
    for c in COLS:
        d[c] = d[c].astype(str).str.strip()
    d["municipio_origen_ruta"] = d["municipio_origen_ruta"].str.zfill(5)
    d["municipio_destino_ruta"] = d["municipio_destino_ruta"].str.zfill(5)
    d["fecha"] = pd.to_datetime(d["fecha_despacho"].str[:10], format="%Y-%m-%d", errors="coerce")
    d["hora"] = pd.to_numeric(d["hora_despacho"], errors="coerce")
    d["n_desp"] = pd.to_numeric(d["despachos"], errors="coerce")
    d["pax"] = pd.to_numeric(d["pasajeros"], errors="coerce")

    flags = pd.DataFrame(index=d.index)
    flags["duplicado_exacto"] = df.duplicated(keep="first").to_numpy()
    flags["fecha_invalida"] = d["fecha"].isna()
    flags["hora_invalida"] = ~d["hora"].between(0, 23)
    flags["despachos_no_positivos"] = ~(d["n_desp"] > 0)
    flags["pasajeros_invalidos"] = d["pax"].isna() | (d["pax"] < 0)
    flags["pasajeros_cero"] = (d["pax"] == 0) & (d["n_desp"] > 0)
    flags["origen_igual_destino"] = d["municipio_origen_ruta"] == d["municipio_destino_ruta"]
    cap_reg = d["clase_vehiculo"].map(cap).astype(float)
    flags["clase_sin_capacidad"] = cap_reg.isna()
    flags["sobrecupo"] = (d["pax"] / d["n_desp"].where(d["n_desp"] > 0)) > cap_reg * dcfg["factor_sobrecupo"]
    # En despachos ORIGEN, el municipio de origen debería ser el de la terminal (moda por terminal).
    org = d["tipo_despacho"] == "ORIGEN"
    moda = d[org].groupby("terminal")["municipio_origen_ruta"].agg(lambda s: s.mode().iat[0])
    flags["origen_distinto_terminal"] = org & (d["municipio_origen_ruta"] != d["terminal"].map(moda))
    if divipola:
        flags["codigo_no_divipola"] = (~d["municipio_origen_ruta"].isin(divipola.keys())
                                       | ~d["municipio_destino_ruta"].isin(divipola.keys()))
    if dcfg.get("fecha_min"):
        flags["fuera_de_periodo"] = d["fecha"] < pd.Timestamp(dcfg["fecha_min"])
    if dcfg.get("fecha_max"):
        flags["fuera_de_periodo"] = flags.get("fuera_de_periodo", False) | (d["fecha"] > pd.Timestamp(dcfg["fecha_max"]))

    tratamiento = {
        "duplicado_exacto": "eliminado" if dcfg["duplicados"] == "eliminar" else "conservado",
        "fecha_invalida": "eliminado", "pasajeros_invalidos": "eliminado",
        "despachos_no_positivos": "eliminado", "fuera_de_periodo": "eliminado",
        "sobrecupo": "eliminado" if dcfg["registros_imposibles"] == "eliminar" else "marcado",
        "hora_invalida": "marcado (no afecta el total diario)",
        "pasajeros_cero": "conservado (suma 0 pasajeros; cuenta como despacho)",
        "origen_igual_destino": "conservado y marcado", "clase_sin_capacidad": "marcado",
        "origen_distinto_terminal": "conservado y marcado", "codigo_no_divipola": "marcado",
    }
    resumen = pd.DataFrame({
        "inconsistencia": flags.columns,
        "registros": [int(flags[c].sum()) for c in flags.columns],
        "pct": [100 * flags[c].mean() for c in flags.columns],
        "tratamiento": [tratamiento.get(c, "marcado") for c in flags.columns],
    })
    ejemplos = pd.concat([df.loc[flags[c]].head(5).assign(inconsistencia=c)
                          for c in flags.columns if flags[c].any()], ignore_index=True) \
        if flags.any().any() else pd.DataFrame()

    quitar = flags["fecha_invalida"] | flags["pasajeros_invalidos"] | flags["despachos_no_positivos"]
    if "fuera_de_periodo" in flags:
        quitar |= flags["fuera_de_periodo"]
    if dcfg["duplicados"] == "eliminar":
        quitar |= flags["duplicado_exacto"]
    if dcfg["registros_imposibles"] == "eliminar":
        quitar |= flags["sobrecupo"].fillna(False)
    d = d.loc[~quitar].copy()
    d["sobrecupo"] = flags.loc[d.index, "sobrecupo"].fillna(False).to_numpy()
    d["origen"] = d["municipio_origen_ruta"]
    d["destino"] = d["municipio_destino_ruta"]
    d["ruta"] = d["origen"] + "-" + d["destino"]
    print(f"Registros: {n0:,} leídos, {quitar.sum():,} eliminados, {len(d):,} usados")
    return d, resumen, ejemplos


def capacidad_por_clase(d: pd.DataFrame, cap: dict) -> pd.DataFrame:
    x = d.assign(pax_por_desp=d["pax"] / d["n_desp"])
    t = x.groupby("clase_vehiculo")["pax_por_desp"].describe(percentiles=[0.5, 0.95, 0.99])
    t["capacidad_config"] = t.index.map(cap)
    return t.reset_index()


# ------------------------------------------------------------------ rutas
def resumen_rutas(d: pd.DataFrame, divipola: dict) -> pd.DataFrame:
    dias_total = (d["fecha"].max() - d["fecha"].min()).days + 1
    g = d.groupby("ruta")
    r = pd.DataFrame({
        "origen": g["origen"].first(), "destino": g["destino"].first(),
        "pasajeros_total": g["pax"].sum(), "despachos_total": g["n_desp"].sum(),
        "dias_con_registro": g["fecha"].nunique(),
        "primera_fecha": g["fecha"].min(), "ultima_fecha": g["fecha"].max(),
    })
    r["cobertura"] = r["dias_con_registro"] / dias_total
    clase = d.groupby(["ruta", "clase_vehiculo"])["n_desp"].sum().reset_index() \
        .sort_values("n_desp", ascending=False).drop_duplicates("ruta").set_index("ruta")["clase_vehiculo"]
    r["clase_dominante"] = clase
    r["pax_por_despacho"] = r["pasajeros_total"] / r["despachos_total"]
    r["nombre_origen"] = r["origen"].map(divipola).fillna("")
    r["nombre_destino"] = r["destino"].map(divipola).fillna("")
    return r.sort_values("pasajeros_total", ascending=False).reset_index()


def seleccionar_rutas(rutas: pd.DataFrame, cfg: dict) -> list[str]:
    s = cfg["seleccion"]
    n = cfg["demo"]["n_rutas"] if cfg.get("_demo") else s["n_rutas"]
    existentes = set(rutas["ruta"])
    if s["rutas"]:
        elegidas = [str(x) for x in s["rutas"]]
        faltan = [x for x in elegidas if x not in existentes]
        if faltan:
            raise ValueError(f"Rutas del config que no aparecen en los datos: {faltan}")
    else:
        cand = rutas[rutas["cobertura"] >= s["cobertura_min"]]
        if cand.empty:
            print(f"ATENCIÓN: ninguna ruta tiene cobertura >= {s['cobertura_min']}; se usan las de mayor volumen.")
            cand = rutas
        elegidas = []
        for rt in cand["ruta"]:
            if len(elegidas) >= n:
                break
            # no contar el regreso de una ruta ya elegida como ruta principal nueva
            if rt not in elegidas and ruta_inversa(rt) not in elegidas:
                elegidas.append(rt)
    if s["incluir_regreso"]:
        for rt in list(elegidas):
            inv = ruta_inversa(rt)
            if inv in existentes and inv not in elegidas:
                elegidas.append(inv)
            elif inv not in existentes:
                print(f"ATENCIÓN: la ruta {rt} no tiene sentido de regreso en los datos.")
    return elegidas


# ------------------------------------------------------------------ series diarias
def leer_actividad(path) -> pd.DataFrame | None:
    """Registros por municipio de origen y día (todas las rutas), de `descargar_datos.py actividad`.
    Sirve para separar 'la ruta no tuvo viajes' (0) de 'la terminal no reportó' (falla de reporte)."""
    if not path or not resolve(path).exists():
        print("(Sin archivo de actividad de terminales: se infiere de las rutas descargadas)")
        return None
    a = pd.read_csv(resolve(path), dtype=str)
    a["origen"] = a["municipio_origen_ruta"].str.strip().str.zfill(5)
    a["fecha"] = pd.to_datetime(a["fecha_despacho"].str[:10], format="%Y-%m-%d", errors="coerce")
    a["registros"] = pd.to_numeric(a["registros"], errors="coerce").fillna(0)
    a = a.dropna(subset=["fecha"]).groupby(["origen", "fecha"], as_index=False)["registros"].sum()
    print(f"Actividad de terminales: {len(a):,} pares municipio-día de {resolve(path).name}")
    return a


def reporte_por_dia(d: pd.DataFrame, actividad: pd.DataFrame | None, origen: str,
                    fechas: pd.DatetimeIndex, umbral: float) -> tuple[np.ndarray, np.ndarray]:
    """Para un municipio de origen devuelve (activa, parcial) por día.
    activa : la terminal reportó al menos un registro ese día.
    parcial: reportó, pero con menos de `umbral` x su mediana de registros diarios (reporte
             incompleto, p. ej. diciembre de 2025): ese día tampoco es confiable."""
    if actividad is not None and (actividad["origen"] == origen).any():
        reg = actividad[actividad["origen"] == origen].set_index("fecha")["registros"]
    else:
        reg = d[d["origen"] == origen].groupby("fecha").size().astype(float)
    reg = reg.reindex(fechas).fillna(0.0)
    activa = (reg > 0).to_numpy()
    ref = reg[reg > 0].median() if activa.any() else 0.0
    parcial = activa & (reg.to_numpy() < umbral * ref)
    return activa, parcial


def construir_series(d: pd.DataFrame, elegidas: list[str], cfg: dict, cal: pd.DataFrame) -> pd.DataFrame:
    dcfg = cfg["datos"]
    sub = d[d["ruta"].isin(elegidas)]
    inicio = sub.groupby("ruta")["fecha"].min().max()      # ventana común a todas las rutas
    fin = sub.groupby("ruta")["fecha"].max().min()
    fechas = pd.date_range(inicio, fin, freq="D")
    if len(fechas) < 120:
        raise ValueError(f"Las rutas elegidas solo coinciden {len(fechas)} días ({inicio.date()} a {fin.date()}). "
                         "Se necesitan series largas: usen el conjunto completo o elijan otras rutas.")
    actividad = leer_actividad(cfg["paths"].get("actividad"))
    umbral = float(dcfg.get("umbral_reporte_parcial", 0.3))

    diario = sub.groupby(["ruta", "fecha"]).agg(pasajeros=("pax", "sum"), despachos=("n_desp", "sum"),
                                                n_registros=("pax", "size"),
                                                registros_sobrecupo=("sobrecupo", "sum"))
    filas = []
    for rt in elegidas:
        o, de = rt.split("-")
        s = diario.loc[rt].reindex(fechas) if rt in diario.index.get_level_values(0) else \
            pd.DataFrame(index=fechas, columns=diario.columns, dtype=float)
        s = s.copy()
        s.index.name = "fecha"
        sin_reg = s["pasajeros"].isna()
        terminal_activa, parcial = reporte_por_dia(d, actividad, o, fechas, umbral)
        falla = (sin_reg.to_numpy() & ~terminal_activa) | parcial
        s.loc[sin_reg.to_numpy() & terminal_activa, ["pasajeros", "despachos", "n_registros", "registros_sobrecupo"]] = 0
        s["imputado"] = 0
        y = s["pasajeros"].to_numpy(dtype=float, copy=True)
        if dcfg["dia_sin_terminal"] == "cero":
            y[falla] = 0
        else:
            for i in np.where(falla)[0]:
                prev = [y[j] for j in (i - 7, i - 14, i - 21, i - 28) if j >= 0 and not np.isnan(y[j])]
                y[i] = float(np.median(prev)) if prev else 0.0
            s.loc[falla, "imputado"] = 1
        s["pasajeros"] = y
        huecos = _huecos(fechas, falla)
        if huecos:
            print(f"ATENCIÓN {rt}: periodos sin reporte (o con reporte parcial) >= 7 días: "
                  + ", ".join(f"{a.date()} a {b.date()} ({n} d)" for a, b, n in huecos))
        s["despachos"] = s["despachos"].fillna(0)
        s["n_registros"] = s["n_registros"].fillna(0)
        s["registros_sobrecupo"] = s["registros_sobrecupo"].fillna(0)
        s["pasajeros_original"] = s["pasajeros"]
        s["atipico"] = marcar_atipicos(s["pasajeros"], cal.reindex(fechas), dcfg["atipicos"])
        if dcfg["atipicos"]["tratamiento"] == "winsorizar":
            s["pasajeros"] = winsorizar(s["pasajeros"], s["atipico"], dcfg["atipicos"])
        s["ruta"], s["origen"], s["destino"] = rt, o, de
        filas.append(s.reset_index())
    out = pd.concat(filas, ignore_index=True)
    for c in ["pasajeros", "pasajeros_original", "despachos", "n_registros", "registros_sobrecupo"]:
        out[c] = out[c].astype(float)
    return out[["fecha", "ruta", "origen", "destino", "pasajeros", "pasajeros_original", "despachos",
                "n_registros", "registros_sobrecupo", "imputado", "atipico"]]


def _huecos(fechas, falla, minimo: int = 7):
    """Rachas de días seguidos sin reporte de la terminal (>= minimo días)."""
    out, ini = [], None
    for i, f in enumerate(list(falla) + [False]):
        if f and ini is None:
            ini = i
        elif not f and ini is not None:
            if i - ini >= minimo:
                out.append((fechas[ini], fechas[i - 1], i - ini))
            ini = None
    return out


def _z_robusto(y: pd.Series, ventana: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    ly = np.log1p(y.astype(float))
    med = ly.rolling(ventana, center=True, min_periods=ventana // 2).median()
    mad = (ly - med).abs().rolling(ventana, center=True, min_periods=ventana // 2).median()
    escala = (1.4826 * mad).clip(lower=0.05)
    return (ly - med) / escala, med, escala


def marcar_atipicos(y: pd.Series, cal: pd.DataFrame, acfg: dict) -> pd.Series:
    z, _, _ = _z_robusto(y, acfg["ventana"])
    at = z.abs() > acfg["umbral"]
    if acfg.get("excluir_calendario", True):
        at &= cal["temporada_alta"].to_numpy() == 0
        at &= cal["festivo"].to_numpy() == 0
    return at.fillna(False).astype(int)


def winsorizar(y: pd.Series, atip: pd.Series, acfg: dict) -> pd.Series:
    z, med, esc = _z_robusto(y, acfg["ventana"])
    lim = np.expm1(med + np.sign(z) * acfg["umbral"] * esc)
    return y.where(atip == 0, lim.clip(lower=0))


# ------------------------------------------------------------------ principal
def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    cfg = load_config(args)
    od = out_dir(cfg, "datos")

    crudo = leer_crudo(cfg["paths"]["raw"])
    divipola = leer_divipola(cfg["paths"].get("divipola"))
    print(f"Archivo: {resolve(cfg['paths']['raw'])}\n{len(crudo):,} registros x {crudo.shape[1]} variables")
    for c in ["tipo_despacho", "clase_vehiculo", "nivel_servicio"]:
        print(f"  {c}: {crudo[c].value_counts().to_dict()}")

    d_todo, anomalias, ejemplos = limpiar(crudo, cfg, divipola)
    anomalias.to_csv(od / "anomalias_resumen.csv", index=False)
    if len(ejemplos):
        ejemplos.to_csv(od / "anomalias_ejemplos.csv", index=False)
    print("\nInconsistencias por registro:\n" + anomalias.round(2).to_string(index=False))
    capacidad_por_clase(d_todo, cfg["operacion"]["capacidad"]).to_csv(od / "capacidad_por_clase.csv", index=False)

    d = d_todo[d_todo["tipo_despacho"].isin(cfg["datos"]["tipos_despacho"])]
    print(f"\nTipos de despacho usados {cfg['datos']['tipos_despacho']}: {len(d):,} registros")
    rutas = resumen_rutas(d, divipola)
    elegidas = seleccionar_rutas(rutas, cfg)
    rutas["seleccionada"] = rutas["ruta"].isin(elegidas)
    rutas.to_csv(od / "rutas.csv", index=False)
    print("\nRutas seleccionadas:")
    print(rutas[rutas.seleccionada][["ruta", "nombre_origen", "nombre_destino", "pasajeros_total",
                                     "cobertura", "clase_dominante"]].to_string(index=False))

    inicio, fin = d["fecha"].min(), d["fecha"].max()
    eventos = pd.read_csv(resolve(cfg["paths"]["eventos"])) if cfg["paths"].get("eventos") else None
    cal = construir_calendario(inicio - pd.Timedelta(days=60), fin + pd.Timedelta(days=120),
                               cfg["calendario"], eventos)
    cal.to_csv(od / "calendario.csv")

    series = construir_series(d, elegidas, cfg, cal)
    path = save_table(series, od / "series_diarias")
    por_ruta = series.groupby("ruta").agg(dias=("fecha", "size"), pasajeros_dia=("pasajeros", "mean"),
                                          dias_cero=("pasajeros", lambda s: int((s == 0).sum())),
                                          dias_imputados=("imputado", "sum"), dias_atipicos=("atipico", "sum"))
    print("\nSeries diarias:\n" + por_ruta.round(1).to_string())

    save_json({
        "archivo": str(resolve(cfg["paths"]["raw"])),
        "registros_crudos": len(crudo), "variables": list(crudo.columns), "n_variables": crudo.shape[1],
        "periodo_crudo": [str(d_todo["fecha"].min().date()), str(d_todo["fecha"].max().date())],
        "registros_usados": len(d), "tipos_despacho": cfg["datos"]["tipos_despacho"],
        "duplicados": cfg["datos"]["duplicados"],
        "n_terminales": int(d["terminal"].nunique()), "n_rutas": int(d["ruta"].nunique()),
        "rutas_seleccionadas": elegidas,
        "periodo_series": [str(series["fecha"].min().date()), str(series["fecha"].max().date())],
        "inconsistencias": anomalias.set_index("inconsistencia")["registros"].to_dict(),
        "por_ruta": por_ruta.reset_index().to_dict(orient="records"),
    }, od / "resumen_datos.json")
    print(f"\nSeries: {path}\nResumen: {od / 'resumen_datos.json'}")


if __name__ == "__main__":
    main()
