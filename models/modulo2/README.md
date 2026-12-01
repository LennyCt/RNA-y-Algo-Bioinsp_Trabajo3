# Módulo 2: Clasificación de conducción distractiva

Clasificación de imágenes de conductores en 5 clases (`other_activities`, `safe_driving`,
`talking_phone`, `texting_phone`, `turning`) con el *Multi-Class Driver Behavior Image Dataset*
(Afridi et al., 2024; DOI 10.17632/mzb4b6dff3.1).

## Instalación

Usa el entorno único del repositorio: sigan el [README de la raíz](../../README.md)
(crear `.venv`, instalar PyTorch con CUDA y luego `pip install -r requirements.txt`).

Los datos van en `data/Multi-Class Driver Behavior Image Dataset/Multi-Class Driver Behavior Image Dataset/<clase>/*.jpg`
(raíz del repo). Todos los comandos se lanzan **desde la raíz del repositorio**.

## Orden de ejecución

| Paso | Comando | Qué produce |
|---|---|---|
| 1. Inventario | `python models/modulo2/inventario.py` | conteo y resolución por clase, brillo, ejemplos |
| 2. Partición sin fuga | `python models/modulo2/particion.py` | `outputs/splits/split.csv` + verificación de duplicados |
| 2b. Imágenes procesadas | `python models/modulo2/preprocesar.py` | `outputs/imagenes_256/` (256×256, se versiona; acelera todo) |
| 3. Referencia | `python models/modulo2/baseline.py` | regresión logística sobre ResNet18 congelada |
| 4. Búsqueda | `python models/modulo2/busqueda.py --model scratch` / `--model finetune` | `outputs/search/<modelo>/mejor_config.yaml` |
| 5. Modelo final | `python models/modulo2/train.py --model finetune --config models/modulo2/outputs/search/finetune/mejor_config.yaml` | `outputs/runs/finetune/modelo.pt` (lo usa la app) |
| 6. 30 semillas | `python models/modulo2/semillas.py --model finetune --config .../mejor_config.yaml` | media, desviación, mín. y máx. |
| 7. Evaluación | `python models/modulo2/evaluar.py --run finetune` | matriz de confusión, curvas, aciertos/errores, alertas, Grad-CAM, desempeño por fuente |
| 8. Comparación | `python models/modulo2/comparar.py` | diagrama de cajas y tabla de modelos |
| Arquitectura | `python models/modulo2/arquitectura.py --model scratch` | diagrama `m2_arquitectura_*.png` + tabla capa por capa |
| Fuga | `python models/modulo2/fuga.py --config .../mejor_config.yaml` | misma red con partición aleatoria vs. por sesión: cuánto infla la métrica |

Repitan 5–7 con `--model scratch`.

**Demostración (< 2 min):** `python models/modulo2/demo.py` (requiere `split.csv` e `imagenes_256/`).

## Cambiar parámetros sin tocar el código

Todo está en `config.yaml` y se sobrescribe con `--set`:

```bash
python models/modulo2/train.py --model scratch --set train.lr=0.003 train.optimizer=sgd model.scratch.dropout=0.5
python models/modulo2/evaluar.py --run finetune --set alert.threshold=0.3 alert.cost_missed=10
python models/modulo2/particion.py --set dedup.hamming_threshold=8
```

## Decisiones que hay que revisar con los datos reales

- **Fuga por sesión (importante):** la mayoría de imágenes (6.629 de 640×480, `img_#.jpg`)
  son cuadros de sesiones de grabación: el mismo conductor, carro y fondo en las cinco
  clases. El dataset no trae id de conductor, así que `particion.py` agrupa por sesión con
  Ward sobre embeddings (`grouping.n_clusters`, 150 por defecto) además de los duplicados
  estrictos (`dedup.hamming_threshold=2`, `dedup.cosine_threshold=0.985`). Revisen
  `figures/m2_ejemplos_grupos.png` (cada fila debe ser una misma sesión) y `splits/grupos.csv`.
  Con los umbrales anteriores (6 y 0,95) todo se encadenaba en 3 grupos gigantes y la
  prueba quedaba con 1 imagen.
- **Fuentes:** `split.csv` trae la columna `fuente` (`img_640x480`, `png_fecha`, `celular`)
  según el patrón del nombre; úsenla para reportar el desempeño por fuente.
- **Imágenes dañadas:** 10 archivos (6 `other_activities`, 4 `turning`) vienen dañados
  desde la fuente (contenido en ceros). Se excluyen y se listan en `imagenes_invalidas.csv`.
- **Agrupación de alertas** (`alert.no_alert_classes`): por defecto `safe_driving` y `turning`
  no disparan alerta. Justifíquenlo en el reporte o cámbienlo.
- **Pesos preentrenados**: la primera vez se descargan a `models/modulo2/outputs/weights/`. Versionen
  esa carpeta (o usen Git LFS) para que la app y la demo no dependan de internet.

## Qué versionar

`outputs/splits/`, `outputs/imagenes_256/` (datos procesados), `outputs/runs/*/metricas.json`, `historia.csv`, `por_semilla.csv`,
`resumen.json`, el `modelo.pt` final de cada familia y `outputs/figures/`. Los `features/*.npz`
se pueden regenerar.
