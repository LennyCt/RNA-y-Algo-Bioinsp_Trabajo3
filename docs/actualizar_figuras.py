"""Copia las figuras de los módulos a docs/assets/ para que el reporte (GitHub Pages) las muestre.

Uso (desde la raíz del repositorio, después de correr evaluar.py y negocio.py):
  python docs/actualizar_figuras.py

Las figuras se regeneran siempre desde el código de cada módulo; esta carpeta solo guarda la copia
publicada. Si una figura que cita el reporte no existe, el script lo avisa.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs"
FUENTES = {
    "m1": RAIZ / "models" / "modulo1" / "outputs" / "figures",
    "m2": RAIZ / "models" / "modulo2" / "outputs" / "figures",
    "m3": RAIZ / "models" / "modulo3" / "outputs" / "figures",
}


def main():
    for clave, origen in FUENTES.items():
        destino = DOCS / "assets" / clave
        destino.mkdir(parents=True, exist_ok=True)
        if not origen.exists():
            print(f"(sin figuras en {origen})")
            continue
        n = 0
        for f in sorted(origen.glob("*.png")):
            if "_demo_" in f.name:
                continue
            shutil.copy2(f, destino / f.name)
            n += 1
        print(f"{clave}: {n} figuras copiadas a {destino.relative_to(RAIZ)}")

    citadas = set()
    for post in list((DOCS / "_posts").glob("*.md")) + list(DOCS.glob("*-reporte-tecnico.md")):
        citadas |= set(re.findall(r"/assets/(m\d/[\w\-\.]+\.png)", post.read_text(encoding="utf-8")))
    faltan = sorted(c for c in citadas if not (DOCS / "assets" / c).exists())
    if faltan:
        print("\nATENCIÓN: el reporte cita figuras que aún no existen:")
        for c in faltan:
            print(f"  docs/assets/{c}")
    else:
        print("\nTodas las figuras citadas en el reporte existen.")


if __name__ == "__main__":
    main()
