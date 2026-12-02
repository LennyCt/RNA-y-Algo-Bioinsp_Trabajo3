# Reporte técnico (GitHub Pages)

El reporte se publica como entrada de blog con GitHub Pages (Jekyll, tema `minima`).

```
docs/
├── _config.yml                         # título, baseurl (= nombre del repositorio), MathJax
├── index.md                            # portada: enlaces al repositorio, la app y el video
├── _posts/2026-12-01-reporte-tecnico.md  # el reporte (una sola entrada)
├── assets/m1/, assets/m2/, assets/m3/  # copias de las figuras de cada módulo
└── actualizar_figuras.py               # copia las figuras desde models/moduloN/outputs/figures
```

## Publicar

1. Regenerar las figuras de cada módulo (`evaluar.py`, `negocio.py`, `descriptivo.py`, ...).
2. Copiarlas al sitio y revisar que no falte ninguna figura citada:
   ```bash
   python docs/actualizar_figuras.py
   ```
3. Hacer commit y push de `docs/`.
4. Solo la primera vez: en GitHub, *Settings → Pages → Build and deployment → Source: Deploy from a
   branch → Branch: `main`, carpeta `/docs`*. La página queda en
   `https://<usuario>.github.io/RNA-y-Algo-Bioinsp_Trabajo3/`.
   Si el repositorio tiene otro nombre, cambien `baseurl` en `_config.yml`.

## Convenciones

- Figuras: `![Figura N]({{ '/assets/m1/archivo.png' | relative_url }})` seguida de una línea
  *Figura N.* con título y *Fuente:*. Toda figura y tabla debe citarse en el texto.
- Ecuaciones: `$$ ... $$` (en línea dentro de un párrafo, o en bloque en su propia línea).
- Lo marcado **PENDIENTE** o **[VERIFICAR]** debe resolverse antes de la entrega.
