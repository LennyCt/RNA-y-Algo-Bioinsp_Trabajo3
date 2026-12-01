"""Calendario colombiano como variables exógenas (todas conocidas con más de 30 días de anticipación).

Festivos según la Ley 51 de 1983 (traslado de festivos al lunes siguiente) y la fecha de
Pascua (algoritmo de Meeus/Jones/Butcher para el calendario gregoriano). Citen en el reporte
la ley desde su fuente primaria (Diario Oficial / SUIN-Juriscol), no este archivo.

Uso (genera outputs/datos/calendario.csv y lo imprime):
  python models/modulo1/calendario.py --desde 2019-01-01 --hasta 2025-12-31
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

BANDERAS = ["festivo", "fin_semana_largo", "dia_previo_festivo", "semana_santa", "fin_de_anio",
            "vacaciones", "receso_octubre", "pandemia_cierre", "pandemia_recuperacion"]


def pascua(anio: int) -> date:
    """Domingo de Resurrección (algoritmo anónimo gregoriano)."""
    a = anio % 19
    b, c = divmod(anio, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = (h + l - 7 * m + 114) % 31 + 1
    return date(anio, mes, dia)


def _siguiente_lunes(d: date) -> date:
    return d + timedelta(days=(7 - d.weekday()) % 7)


def festivos_colombia(anio: int) -> dict[date, str]:
    p = pascua(anio)
    fijos = {date(anio, 1, 1): "Año Nuevo", date(anio, 5, 1): "Día del Trabajo",
             date(anio, 7, 20): "Independencia", date(anio, 8, 7): "Batalla de Boyacá",
             date(anio, 12, 8): "Inmaculada Concepción", date(anio, 12, 25): "Navidad",
             p - timedelta(days=3): "Jueves Santo", p - timedelta(days=2): "Viernes Santo"}
    trasladables = {date(anio, 1, 6): "Reyes Magos", date(anio, 3, 19): "San José",
                    date(anio, 6, 29): "San Pedro y San Pablo", date(anio, 8, 15): "Asunción",
                    date(anio, 10, 12): "Día de la Raza", date(anio, 11, 1): "Todos los Santos",
                    date(anio, 11, 11): "Independencia de Cartagena",
                    p + timedelta(days=39): "Ascensión", p + timedelta(days=60): "Corpus Christi",
                    p + timedelta(days=68): "Sagrado Corazón"}
    out = dict(fijos)
    for d, nombre in trasladables.items():
        out[_siguiente_lunes(d)] = nombre
    return out


def _rango_anual(fechas: pd.DatetimeIndex, inicio_mmdd: str, fin_mmdd: str) -> np.ndarray:
    """Marca los días dentro de [MM-DD inicio, MM-DD fin] en cada año (admite cruzar el año)."""
    md = fechas.strftime("%m-%d")
    if inicio_mmdd <= fin_mmdd:
        return ((md >= inicio_mmdd) & (md <= fin_mmdd))
    return ((md >= inicio_mmdd) | (md <= fin_mmdd))


def _rango_fechas(fechas: pd.DatetimeIndex, rango) -> np.ndarray:
    if not rango:
        return np.zeros(len(fechas), dtype=bool)
    a, b = pd.Timestamp(rango[0]), pd.Timestamp(rango[1])
    return np.asarray((fechas >= a) & (fechas <= b))


def construir_calendario(desde, hasta, cfg_cal: dict, eventos: pd.DataFrame | None = None) -> pd.DataFrame:
    fechas = pd.date_range(pd.Timestamp(desde), pd.Timestamp(hasta), freq="D")
    cal = pd.DataFrame(index=fechas)
    cal.index.name = "fecha"
    cal["dow"] = fechas.dayofweek

    fest = {}
    for anio in range(fechas.min().year - 1, fechas.max().year + 2):
        fest.update(festivos_colombia(anio))
    cal["nombre_festivo"] = [fest.get(d.date(), "") for d in fechas]
    cal["festivo"] = (cal["nombre_festivo"] != "").astype(int)

    # Fin de semana largo: bloque de >= 3 días seguidos sin trabajo (sábado, domingo o festivo).
    no_lab = ((cal["dow"] >= 5) | (cal["festivo"] == 1)).to_numpy()
    bloque = np.cumsum(np.r_[True, no_lab[1:] != no_lab[:-1]])
    largo = pd.Series(no_lab).groupby(bloque).transform("size").to_numpy()
    cal["fin_semana_largo"] = (no_lab & (largo >= 3)).astype(int)
    # Día hábil previo a un festivo o a un puente (salida de viajeros).
    sig_inicio = np.r_[(cal["fin_semana_largo"].to_numpy()[1:] == 1) | (cal["festivo"].to_numpy()[1:] == 1), False]
    cal["dia_previo_festivo"] = ((~no_lab) & sig_inicio).astype(int)

    ss = np.zeros(len(fechas), dtype=bool)
    for anio in range(fechas.min().year, fechas.max().year + 1):
        p = pd.Timestamp(pascua(anio))
        ss |= np.asarray((fechas >= p - pd.Timedelta(days=7)) & (fechas <= p))   # Domingo de Ramos a Pascua
    cal["semana_santa"] = ss.astype(int)

    cal["fin_de_anio"] = _rango_anual(fechas, *cfg_cal["fin_de_anio"]).astype(int)
    vac = np.zeros(len(fechas), dtype=bool)
    for r in cfg_cal.get("vacaciones_escolares", []):
        vac |= _rango_anual(fechas, r[0], r[1])
    cal["vacaciones"] = vac.astype(int)

    rec = np.zeros(len(fechas), dtype=bool)
    if cfg_cal.get("receso_octubre", False):
        for anio in range(fechas.min().year, fechas.max().year + 1):
            lunes = pd.Timestamp(_siguiente_lunes(date(anio, 10, 12)))
            rec |= np.asarray((fechas >= lunes - pd.Timedelta(days=7)) & (fechas <= lunes))
    cal["receso_octubre"] = rec.astype(int)

    pand = cfg_cal.get("pandemia", {}) or {}
    cal["pandemia_cierre"] = _rango_fechas(fechas, pand.get("cierre")).astype(int)
    cal["pandemia_recuperacion"] = _rango_fechas(fechas, pand.get("recuperacion")).astype(int)

    doy = fechas.dayofyear.to_numpy()
    cal["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    cal["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    if eventos is not None and len(eventos):
        ev = set(pd.to_datetime(eventos["fecha"]).dt.normalize())
        cal["evento"] = [int(d in ev) for d in fechas]

    cal["temporada_alta"] = ((cal["fin_semana_largo"] + cal["dia_previo_festivo"] + cal["semana_santa"]
                              + cal["fin_de_anio"]) > 0).astype(int)
    return cal


def nombres_features(cal: pd.DataFrame) -> list[str]:
    cols = [f"dow_{i}" for i in range(7)] + BANDERAS + ["doy_sin", "doy_cos"]
    if "evento" in cal.columns:
        cols.append("evento")
    return cols


def matriz_calendario(cal: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Matriz (n_días, k) de variables de calendario para los modelos."""
    dow = np.eye(7, dtype=np.float32)[cal["dow"].to_numpy()]
    resto = [c for c in nombres_features(cal) if not c.startswith("dow_")]
    X = np.concatenate([dow, cal[resto].to_numpy(dtype=np.float32)], axis=1)
    return X, nombres_features(cal)


if __name__ == "__main__":
    from common import base_parser, load_config, out_dir

    p = base_parser(__doc__)
    p.add_argument("--desde", default="2019-01-01")
    p.add_argument("--hasta", default="2026-12-31")
    args = p.parse_args()
    cfg = load_config(args)
    cal = construir_calendario(args.desde, args.hasta, cfg["calendario"])
    path = out_dir(cfg, "datos") / "calendario_consulta.csv"
    cal.to_csv(path)
    print(cal[cal.festivo == 1][["nombre_festivo"]].to_string())
    print(f"\nGuardado en {path}")
