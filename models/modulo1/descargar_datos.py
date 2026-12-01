"""Descarga del conjunto 'Operación de pasajeros y despacho de vehículos' (Superintendencia de
Transporte, datos.gov.co, id eh75-8ah6) vía API SODA 2.

El conjunto completo tiene ~49 millones de filas (desde 2021-01-01): NO se descarga entero, y
cada consulta se parte en bloques de fechas (--dias, 31 por defecto) para que el servidor
responda antes del tiempo de espera. Cada bloque terminado se guarda en
data/supertransporte_despachos/_cache/: si algo falla, relancen el mismo comando y seguirá
donde iba.

  1. Ranking de rutas (agregado en el servidor):
       python models/modulo1/descargar_datos.py ranking --desde 2025-01-01
     -> rutas_ranking.csv

  2. Actividad diaria de cada terminal de origen:
       python models/modulo1/descargar_datos.py actividad
     -> actividad_terminales.csv

  3. Registros crudos SOLO de las rutas elegidas (y su regreso):
       python models/modulo1/descargar_datos.py rutas --top 6
       python models/modulo1/descargar_datos.py rutas --rutas 11001-05001 11001-76001
     -> despachos_pasajeros_carretera.csv

  Prueba rápida de conexión (un solo bloque de 7 días):
       python models/modulo1/descargar_datos.py ranking --desde 2025-03-01 --hasta 2025-03-07

Un bloque que agota los reintentos se divide solo en mitades (hasta 1 día por consulta).
Token opcional (evita el throttling): export SODA_APP_TOKEN=xxxx
(se crea gratis en https://www.datos.gov.co/profile/edit/developer_settings).
"""
import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE = "https://www.datos.gov.co/resource/eh75-8ah6"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "supertransporte_despachos"
CACHE = DATA_DIR / "_cache"
INICIO_DATOS = "2021-01-01"


# ------------------------------------------------------------------ HTTP
def pedir(ext, params, token, timeout, reintentos=3):
    url = f"{BASE}.{ext}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url)
    if token:
        req.add_header("X-App-Token", token)
    for intento in range(reintentos):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            cuerpo = e.read().decode("utf-8", "replace")[:500]
            if 400 <= e.code < 500 and e.code != 429:
                raise RuntimeError(f"HTTP {e.code}: {cuerpo}\nURL: {url}") from e
            motivo = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            motivo = str(e)
        espera = min(120, 2 ** intento * 5)
        print(f"    {motivo}; reintento {intento + 1}/{reintentos} en {espera}s", file=sys.stderr)
        time.sleep(espera)
    raise TimeoutError(f"La petición falló {reintentos} veces.\nURL: {url}")


# ------------------------------------------------------------------ bloques de fechas con caché
def bloques(desde, hasta, dias):
    a = date.fromisoformat(desde or INICIO_DATOS)
    fin = date.fromisoformat(hasta) if hasta else date.today()
    while a <= fin:
        b = min(fin, a + timedelta(days=dias - 1))
        yield a.isoformat(), b.isoformat()
        a = b + timedelta(days=1)


def where_fechas(a, b):
    return f"fecha_despacho >= '{a}T00:00:00' AND fecha_despacho <= '{b}T23:59:59'"


def _bloque(carpeta, a, b, fn, nivel=0):
    """Descarga el bloque [a, b] o, si falla, lo divide en dos mitades (hasta 1 día).
    Devuelve la lista de archivos que lo cubren, en orden."""
    f = carpeta / f"{a}_{b}.csv"
    marca = carpeta / f"{a}_{b}.dividido"
    if f.exists():
        return [f], "caché"
    da, db = date.fromisoformat(a), date.fromisoformat(b)
    if not marca.exists():
        try:
            t0 = time.time()
            texto = fn(a, b)
            tmp = f.with_suffix(".parcial")
            tmp.write_text(texto, encoding="utf-8")
            tmp.replace(f)
            return [f], f"{time.time() - t0:.0f}s"
        except TimeoutError:
            if da == db:
                raise
            print(f"    {a} a {b} no responde: se divide en dos", file=sys.stderr)
            marca.write_text("", encoding="utf-8")
    mitad = da + timedelta(days=(db - da).days // 2)
    izq, _ = _bloque(carpeta, a, mitad.isoformat(), fn, nivel + 1)
    der, _ = _bloque(carpeta, (mitad + timedelta(days=1)).isoformat(), b, fn, nivel + 1)
    return izq + der, "dividido"


def por_bloques(nombre, clave, desde, hasta, dias, fn):
    """Ejecuta fn(a, b) -> texto CSV por bloque y guarda cada bloque en _cache/. Un bloque que no
    responde se parte en mitades automáticamente. Devuelve las rutas de los archivos en orden."""
    carpeta = CACHE / f"{nombre}_{hashlib.md5(clave.encode()).hexdigest()[:8]}"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "consulta.txt").write_text(clave, encoding="utf-8")
    archivos = []
    lista = list(bloques(desde, hasta, dias))
    for j, (a, b) in enumerate(lista, 1):
        fs, estado = _bloque(carpeta, a, b, fn)
        n = sum(sum(1 for _ in open(f, encoding="utf-8")) - 1 for f in fs)
        archivos.extend(fs)
        print(f"  [{j}/{len(lista)}] {a} a {b}: {max(n, 0):,} filas ({estado})")
    return archivos


def leer_bloques(archivos):
    filas = []
    for f in archivos:
        filas.extend(csv.DictReader(open(f, encoding="utf-8")))
    return filas


def paginar(params, token, limit, timeout):
    """Devuelve el CSV completo (un encabezado) de una consulta paginada."""
    partes, offset = [], 0
    while True:
        texto = pedir("csv", {**params, "$limit": limit, "$offset": offset}, token, timeout)
        lineas = texto.splitlines(keepends=True)
        if not partes:
            partes.append(lineas[0] if lineas else "")
        filas = lineas[1:]
        partes.extend(filas)
        if len(filas) < limit:
            return "".join(partes)
        offset += limit


def escribir_csv(filas, columnas, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".parcial")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    tmp.replace(out)
    print(f"Listo: {len(filas):,} filas en {out}")


def concatenar(archivos, out):
    """Une los CSV de los bloques en `out` sin cargarlos en memoria."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".parcial")
    total, encabezado = 0, None
    with open(tmp, "w", encoding="utf-8", newline="") as g:
        for f in archivos:
            with open(f, encoding="utf-8") as h:
                primera = h.readline()
                if not primera.strip():
                    continue
                if encabezado is None:
                    encabezado = primera
                    g.write(primera)
                for linea in h:
                    g.write(linea)
                    total += 1
    tmp.replace(out)
    print(f"Listo: {total:,} filas en {out}")


# ------------------------------------------------------------------ 1. ranking de rutas
def cmd_ranking(a, token):
    def fn(x, y):
        return paginar({
            "$select": "municipio_origen_ruta, municipio_destino_ruta, sum(pasajeros) AS total_pasajeros, "
                       "sum(despachos) AS total_despachos, count(*) AS registros",
            "$where": f"tipo_despacho='{a.tipo}' AND {where_fechas(x, y)}",
            "$group": "municipio_origen_ruta, municipio_destino_ruta",
        }, token, a.limit, a.timeout)

    filas = leer_bloques(por_bloques("ranking", f"ranking|{a.tipo}", a.desde, a.hasta, a.dias, fn))
    acc = {}
    for r in filas:
        k = (r["municipio_origen_ruta"], r["municipio_destino_ruta"])
        t = acc.setdefault(k, {"municipio_origen_ruta": k[0], "municipio_destino_ruta": k[1],
                               "total_pasajeros": 0.0, "total_despachos": 0.0, "registros": 0, "bloques": 0})
        t["total_pasajeros"] += float(r["total_pasajeros"] or 0)
        t["total_despachos"] += float(r["total_despachos"] or 0)
        t["registros"] += int(r["registros"] or 0)
        t["bloques"] += 1
    rank = sorted(acc.values(), key=lambda t: -t["total_pasajeros"])
    out = a.out or DATA_DIR / "rutas_ranking.csv"
    escribir_csv(rank, ["municipio_origen_ruta", "municipio_destino_ruta", "total_pasajeros",
                        "total_despachos", "registros", "bloques"], out)
    print("Las 15 rutas con más pasajeros (incluye duplicados; solo sirve para ordenar):")
    for t in rank[:15]:
        print(f"  {t['municipio_origen_ruta']}-{t['municipio_destino_ruta']}  pasajeros={t['total_pasajeros']:>13,.0f}"
              f"  presente en {t['bloques']} bloques")


# ------------------------------------------------------------------ 2. actividad de terminales
def cmd_actividad(a, token):
    def fn(x, y):
        return paginar({
            "$select": "municipio_origen_ruta, fecha_despacho, count(*) AS registros",
            "$where": f"tipo_despacho='{a.tipo}' AND {where_fechas(x, y)}",
            "$group": "municipio_origen_ruta, fecha_despacho",
        }, token, a.limit, a.timeout)

    filas = leer_bloques(por_bloques("actividad", f"actividad|{a.tipo}", a.desde, a.hasta, a.dias, fn))
    filas.sort(key=lambda r: (r["municipio_origen_ruta"], r["fecha_despacho"]))
    escribir_csv(filas, ["municipio_origen_ruta", "fecha_despacho", "registros"],
                 a.out or DATA_DIR / "actividad_terminales.csv")


# ------------------------------------------------------------------ 3. registros de las rutas elegidas
def elegir_rutas(a):
    if a.rutas:
        rutas = list(a.rutas)
    else:
        ranking = Path(a.ranking or DATA_DIR / "rutas_ranking.csv")
        if not ranking.exists():
            sys.exit(f"No existe {ranking}: corran primero el subcomando 'ranking' o pasen --rutas.")
        rutas = []
        for r in csv.DictReader(open(ranking, encoding="utf-8")):
            o, d = r["municipio_origen_ruta"], r["municipio_destino_ruta"]
            if o == d or f"{o}-{d}" in rutas or f"{d}-{o}" in rutas:
                continue
            rutas.append(f"{o}-{d}")
            if len(rutas) >= a.top:
                break
    if not a.sin_regreso:
        rutas += [f"{r.split('-')[1]}-{r.split('-')[0]}" for r in list(rutas)
                  if f"{r.split('-')[1]}-{r.split('-')[0]}" not in rutas]
    return rutas


def cmd_rutas(a, token):
    rutas = elegir_rutas(a)
    pares = " OR ".join(f"(municipio_origen_ruta='{r.split('-')[0]}' AND municipio_destino_ruta='{r.split('-')[1]}')"
                        for r in rutas)
    base = f"({pares})" + (f" AND tipo_despacho='{a.tipo}'" if a.tipo != "TODOS" else "")
    print(f"Rutas ({len(rutas)}): {rutas}")
    if a.solo_conteo:
        def fn(x, y):
            return pedir("csv", {"$select": "count(*) AS n", "$where": f"{base} AND {where_fechas(x, y)}"},
                         token, a.timeout)
        n = sum(int(r["n"]) for r in leer_bloques(por_bloques("conteo", f"conteo|{base}", a.desde, a.hasta, a.dias, fn)))
        print(f"Filas que cumplen el filtro: {n:,}")
        return

    def fn(x, y):
        return paginar({"$where": f"{base} AND {where_fechas(x, y)}", "$order": ":id"}, token, a.limit, a.timeout)

    archivos = por_bloques("rutas", f"rutas|{base}", a.desde, a.hasta, a.dias, fn)
    concatenar(archivos, a.out or DATA_DIR / "despachos_pasajeros_carretera.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("ranking", "actividad", "rutas"):
        s = sub.add_parser(nombre)
        s.add_argument("--out", default=None)
        s.add_argument("--desde", default=None, help=f"AAAA-MM-DD (por defecto {INICIO_DATOS})")
        s.add_argument("--hasta", default=None, help="AAAA-MM-DD (por defecto hoy)")
        s.add_argument("--dias", type=int, default=31, help="Días por bloque de consulta")
        s.add_argument("--tipo", default="ORIGEN", help="ORIGEN | TRANSITO | TODOS (solo en 'rutas')")
        s.add_argument("--limit", type=int, default=25000, help="Filas por página dentro de un bloque")
        s.add_argument("--timeout", type=int, default=120, help="Segundos de espera por petición")
        if nombre == "rutas":
            s.add_argument("--rutas", nargs="*", default=None, help="origen-destino DIVIPOLA, p. ej. 11001-05001")
            s.add_argument("--top", type=int, default=6, help="Rutas principales tomadas de rutas_ranking.csv")
            s.add_argument("--ranking", default=None)
            s.add_argument("--sin-regreso", action="store_true")
            s.add_argument("--solo-conteo", action="store_true")
    a = ap.parse_args()
    token = os.environ.get("SODA_APP_TOKEN")
    if not token:
        print("(Sin SODA_APP_TOKEN: la API puede limitar las peticiones. Ver la ayuda del script.)")
    {"ranking": cmd_ranking, "actividad": cmd_actividad, "rutas": cmd_rutas}[a.cmd](a, token)


if __name__ == "__main__":
    main()
