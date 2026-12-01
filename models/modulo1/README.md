# Módulo 1: Pronóstico de demanda y planeación de la operación

Pronóstico de pasajeros por ruta y por día a 30 días y dimensionamiento de flota y conductores,
con el conjunto *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de
pasajeros por carretera* (Superintendencia de Transporte, datos.gov.co, id `eh75-8ah6`).

## Instalación

Usa el entorno único del repositorio ([README de la raíz](../../README.md)). Este módulo necesita
además `statsmodels` (descomposición, GLM, Holt-Winters) y `pyarrow` (parquet), ya incluidos en
`requirements.txt`. Todos los comandos se lanzan **desde la raíz del repositorio**.

## Datos

```
data/
├── supertransporte_despachos/
│   ├── rutas_ranking.csv                          # descargar_datos.py ranking
│   ├── actividad_terminales.csv                   # descargar_datos.py actividad
│   ├── despachos_pasajeros_carretera.csv          # descargar_datos.py rutas (solo las rutas elegidas)
│   └── despachos_pasajeros_carretera_muestra.csv  # primeras 1.000 filas, solo para revisar el formato
└── divipola/
    └── divipola_municipios_dane.csv               # opcional: cod_mpio, nombre_mpio, nombre_dpto (DANE)
```

El conjunto completo tiene **~49 millones de filas** (desde el 2021-01-01), así que no se descarga
entero: se ordena las rutas con una agregación en el servidor y se bajan los registros crudos
solo de las rutas elegidas y su regreso (API SODA; el enlace `/resource/eh75-8ah6.csv` sin
parámetros solo trae 1.000 filas):

```bash
python models/modulo1/descargar_datos.py ranking --desde 2025-01-01   # rutas con más pasajeros
python models/modulo1/descargar_datos.py actividad                    # días con reporte por terminal
python models/modulo1/descargar_datos.py rutas --top 6 --solo-conteo  # cuántas filas son
python models/modulo1/descargar_datos.py rutas --top 6                # registros crudos de 6 rutas + regresos
```

Cada consulta se parte en bloques de 31 días (`--dias`) y cada bloque terminado se guarda en
`data/supertransporte_despachos/_cache/` (no se versiona: agréguenlo al `.gitignore`). Si se
interrumpe o un bloque agota los reintentos, relancen el mismo comando y seguirá donde iba; si un
bloque agota los reintentos, se divide solo en mitades (hasta 1 día por consulta). Prueba rápida de conexión:
`python models/modulo1/descargar_datos.py ranking --desde 2025-03-01 --hasta 2025-03-07`.

Las series procesadas que usan los modelos (`outputs/datos/series_diarias.parquet` y
`calendario.csv`) son pequeñas y **se versionan**, para que nada dependa de internet.

## Orden de ejecución

| Paso | Comando | Qué produce |
|---|---|---|
| 1. Series | `python models/modulo1/preparar.py` | `outputs/datos/`: series diarias, rutas, inconsistencias, capacidad observada por clase, calendario |
| 2. Descriptivo | `python models/modulo1/descriptivo.py` | series, descomposición MSTL, día de la semana, mensual, `descriptivo/hipotesis.csv` |
| 3. Referencias | `python models/modulo1/referencia.py` | ingenuo estacional, regresión lineal (rejilla), Holt-Winters |
| 4. Búsqueda | `python models/modulo1/busqueda.py --model mlp` / `--model seq` | `outputs/search/<modelo>/mejor_config.yaml` |
| 5. Modelo final | `python models/modulo1/train.py --model seq --config models/modulo1/outputs/search/seq/mejor_config.yaml` | `outputs/runs/seq/modelo.pt` (lo usa la app) + predicciones |
| 6. 30 semillas | `python models/modulo1/semillas.py --model seq --config .../mejor_config.yaml` | media, desviación, mínimo y máximo |
| 7. Evaluación | `python models/modulo1/evaluar.py` | tabla comparativa, error por horizonte y tramo, pronóstico vs. real con P90, curvas, búsqueda, cajas |
| 8. Negocio | `python models/modulo1/negocio.py` | flota y conductores a 30 días, sensibilidad, valor del pronóstico, temporada alta |
| App | `python models/modulo1/inferencia.py --run seq --ruta 11001-05001` | pronóstico con el modelo guardado + dimensionamiento |

Repitan 5 y 6 con `--model mlp`.

**Demostración (< 2 min):** `python models/modulo1/demo.py` (escribe en `outputs/demo/`).

## Cambiar parámetros sin tocar el código

```bash
python models/modulo1/train.py --model seq --set modelo.seq.tipo=lstm perdida.puntual=negbin train.lr=0.0005
python models/modulo1/train.py --model mlp --set modelo.global=false          # un modelo por ruta
python models/modulo1/preparar.py --set "seleccion.rutas=[11001-05001,05001-11001]"
python models/modulo1/negocio.py --set operacion.ocupacion_objetivo=0.9 operacion.cuantil_dimensionamiento=media
```

## Diseño

- **Objetivo:** pasajeros que abordan en la terminal de origen (`tipo_despacho = ORIGEN`), sumados por
  ruta (municipio origen–destino, DIVIPOLA) y día.
- **Días sin registros:** si la terminal de origen reportó otras rutas ese día, la ruta vale 0; si
  no reportó nada, es una falla de reporte: se imputa (mediana del mismo día de la semana en las 4
  semanas previas), se marca `imputado=1` y se excluye de la pérdida y de las métricas.
- **Sin fuga de información:** pronóstico directo a 30 días desde un origen; las entradas son los
  rezagos hasta el origen y el calendario (festivos por Ley 51 de 1983, Semana Santa, temporadas),
  que se conoce con anticipación. La escala de cada ruta y el MASE usan solo entrenamiento.
- **Partición:** `[entrenamiento | validación 120 d | prueba 150 d]`; en prueba, origen rodante cada
  7 días. Revisen en `resumen_datos.json` / `metricas.json` (`dias_temporada_alta_prueba`) que la
  prueba contenga una temporada alta; si no, muevan `particion.fecha_inicio_test`.
- **Redes:** MLP sobre la ventana de rezagos + calendario futuro; secuencial (LSTM, GRU o CNN-1D)
  como codificador + cabeza densa. Global con embedding de ruta (por defecto) o una por ruta.
- **Pérdida:** NLL Poisson (o binomial negativa, o MSE para comparar) + pinball para el P90. La
  cabeza garantiza P90 ≥ media.
- **Referencias:** su P90 es el cuantil 0,9 de los residuos de validación (por ruta y tramo).

## Decisiones que hay que revisar con los datos reales

- **Duplicados exactos:** en la muestra de 1.000 filas, 211 (21 %) son copias exactas de otra fila y
  ninguna combinación terminal–clase–nivel–ruta–fecha–hora–tipo aparece con valores distintos. Como
  la columna `despachos` ya agrega despachos, se eliminan (`datos.duplicados=eliminar`). Confirmen
  con el conjunto completo y reporten la sensibilidad con `datos.duplicados=conservar`.
- **Despachos con cero pasajeros:** 18 % de la muestra (34 % en `TRANSITO`). Se conservan: suman 0
  pasajeros pero existieron.
- **Inconsistencias del diccionario:** `anomalias_resumen.csv` cuenta origen = destino, códigos fuera
  de DIVIPOLA (si cargan la tabla del DANE), origen distinto de la terminal y pasajeros por despacho
  por encima de la capacidad (comparen `capacidad_por_clase.csv` con `operacion.capacidad`). En la
  muestra hay, por ejemplo, `T.T. DE GARZÓN` (Huila) con origen `08433`, un código del Atlántico (departamento `08`).
- **Inconsistencias entre el diccionario y los datos** (metadatos de datos.gov.co): `clase_vehiculo`
  se describe como identificador numérico del RUNT pero trae texto (`BUS`, `MICROBUS`...);
  `nivel_servicio` y `tipo_despacho` se describen con códigos 1/2/3 y 1/2 pero traen texto; el
  destino se describe como código de *departamento* pero es de municipio (5 dígitos); y la fecha
  se documenta como DD/MM/YYYY pero llega en ISO. Documéntenlas en el reporte.
- **Huecos de reporte:** el archivo de actividad muestra que casi ninguna terminal reportó despachos
  `ORIGEN` entre enero y octubre de 2024, que diciembre de 2025 viene incompleto y que los datos
  llegan hasta comienzos de abril de 2026. Un día cuenta como falla de reporte si la terminal no
  reportó nada o reportó menos de `datos.umbral_reporte_parcial` (30 %) de su mediana de registros
  diarios. `preparar.py` imprime cada hueco ≥ 7 días por ruta; esos días se imputan, se marcan y no
  entran en la pérdida ni en las métricas, y `ventanas.py` descarta los orígenes con más de
  `particion.max_imputado` (20 %) de días imputados en su salida (y en su entrada, en
  entrenamiento). La descomposición MSTL usa el tramo continuo más largo. Documéntenlo como
  limitación.
- **Códigos sospechosos en el ranking:** `76001-47570` sale como segunda ruta con más pasajeros, pero
  `47` es el departamento del Magdalena: un origen en Cali con ese destino y ese volumen parece un
  error de codificación. Verifíquenlo con DIVIPOLA antes de usarla.
- **Pandemia:** el conjunto empieza el 2021-01-01, así que el cierre de 2020 no está en los datos;
  solo se puede contrastar la recuperación.
- **Parámetros VERIFICAR del config** (jornada de conductores, Ley 2101 de 2021, receso escolar,
  fechas de pandemia, capacidades): confírmenlos en la fuente primaria antes de citarlos.
- **Vueltas enteras:** el número de vueltas por vehículo es entero, así que la flota salta de forma
  escalonada cuando el ciclo cruza un divisor de las horas de operación; por eso el tiempo de
  alistamiento puede salir como el parámetro más influyente. Llenen `operacion.rutas` con tiempos
  de viaje reales.

## Qué versionar

`outputs/datos/`, `outputs/runs/*/metricas.json`, `historia.csv`, `por_semilla.csv`, `resumen.json`,
el `modelo.pt` final de cada familia, `outputs/predicciones/`, `outputs/comparacion/`,
`outputs/negocio/` y `outputs/figures/`.
