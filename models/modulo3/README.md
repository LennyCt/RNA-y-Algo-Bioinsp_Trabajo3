# Módulo 3: Recomendación de destinos de viaje

Recomendación de destinos en India con el *Travel Recommendation Dataset* (Mehra, Kaggle):
popularidad, regla por preferencias, ItemKNN e iALS como referencia frente a una red neuronal de
dos torres con variables de contenido del usuario y del destino.

## Instalación

Usa el entorno único del repositorio: sigan el [README de la raíz](../../README.md). No necesita GPU:
los datos son pequeños (~2.000 interacciones) y todo corre en CPU.

**Datos:** los datos procesados ya están versionados en `outputs/datos/`, así que **no hace falta
descargar nada** para correr el módulo. Para regenerarlos desde la fuente, descarguen el ZIP de
<https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset> y descomprímanlo en
`data/travel_recommendation/` (4 CSV: `Expanded_Destinations.csv`, `Final_Updated_Expanded_Users.csv`,
`Final_Updated_Expanded_UserHistory.csv`, `Final_Updated_Expanded_Reviews.csv`).

Todos los comandos se lanzan **desde la raíz del repositorio**.

## Un solo comando

| Qué | Comando | Tiempo (CPU) |
|---|---|---|
| **Demostración** | `python models/modulo3/demo.py` | ~10 s |
| Experimento completo | `python models/modulo3/pipeline.py` | ~2 min |
| Análisis a nivel de los 5 lugares | `python models/modulo3/pipeline.py --desde particion --set data.nivel_item=lugar eval.k=1 "eval.k_lista=[1,2,3]"` | ~1 min |

## Orden de ejecución (lo que hace `pipeline.py`)

| Paso | Comando | Qué produce |
|---|---|---|
| 1. Preparación | `python models/modulo3/preparar.py` | `outputs/datos/` (sin nombres ni correos) + `resumen_datos.json` con las pruebas de que los datos son sintéticos |
| 2. Descriptivo | `python models/modulo3/descriptivo.py` | cola larga, hipótesis H1–H7 con pruebas estadísticas (`outputs/descriptivo/hipotesis.json`) |
| 3. Partición | `python models/modulo3/particion.py` | `outputs/splits/` (train, val, test, test_nuevos) + verificación sin fuga |
| 4. Referencias | `python models/modulo3/referencia.py` | aleatorio, popularidad, contenido, ItemKNN e iALS (malla sobre validación) |
| 5. Búsqueda | `python models/modulo3/busqueda.py` | 30 configuraciones aleatorias de la red → `outputs/search/mejor_config.yaml` |
| 6. Red final | `python models/modulo3/train.py --config models/modulo3/outputs/search/mejor_config.yaml` | `outputs/runs/dos_torres/modelo.pt` (lo usa la app) |
| 7. 30 semillas | `python models/modulo3/semillas.py --config models/modulo3/outputs/search/mejor_config.yaml` | media, desv., mín. y máx. de cada modelo |
| 8. Evaluación | `python models/modulo3/evaluar.py` | P/R/NDCG vs. K, cobertura, pocas vs. muchas, curvas, arquitectura, t-SNE/UMAP, 5 usuarios |
| 9. Negocio | `python models/modulo3/negocio.py` | usuarios nuevos, concentración por lugar, campaña |
| 10. Comparación | `python models/modulo3/comparar.py` | diagramas de caja de 30 semillas, presupuesto, pruebas pareadas |
| 11. Control positivo | `python models/modulo3/control_positivo.py` | mismo flujo con datos sintéticos **con** señal: verifica que el código sí la detecta |

## Cambiar parámetros sin tocar el código

Todo está en `config.yaml` y se sobrescribe con `--set`:

```bash
python models/modulo3/train.py --set model.emb_dim=64 train.loss=bpr train.lr=0.001 train.n_neg=8
python models/modulo3/evaluar.py --set eval.k=5
python models/modulo3/negocio.py --set negocio.usuarios_por_campana=200 negocio.tasa_clic_a_viaje=0.03
python models/modulo3/control_positivo.py --set control_positivo.prob_preferencia=0.6 control_positivo.beta_popularidad=0
python models/modulo3/demo.py --set train.loss=bce model.usar_ids=false
```

## Inferencia (la usa la aplicación web)

```bash
python models/modulo3/inferencia.py --usuario 191 --k 10                  # usuario existente + historial
python models/modulo3/inferencia.py --preferencias Nature Adventure --genero Female --adultos 2 --ninos 1
```

```python
from models.modulo3.inferencia import Recomendador, PREFERENCIAS_DISPONIBLES   # o con sys.path
r = Recomendador()                              # carga outputs/runs/dos_torres/modelo.pt, sin reentrenar
r.historial(191); r.para_usuario(191, k=10)
r.para_perfil(["Beaches", "Historical"], "Male", 2, 0, k=10)   # perfil nuevo desde la lista de preferencias
```

`PREFERENCIAS_DISPONIBLES = ["Beaches", "Historical", "Nature", "Adventure", "City"]`.

## Hallazgos que deben conocer antes de la sustentación

- **Los datos son sintéticos y las interacciones son esencialmente aleatorias.** Los 1.000
  `DestinationID` son 5 lugares que se repiten en ciclo (`id mod 5`); las preferencias siguen
  `UserID mod 3`; las fechas y los textos de reseña siguen `HistoryID mod 3` y `ReviewID mod 3`
  (`resumen_datos.json`). La calificación no depende de nada (H2–H5) y un usuario no repite tipo más
  que el azar (H6, p = 0,37). Solo H1 es significativa, con efecto mínimo (42,3 % de coincidencia
  con la preferencia frente a 40 % esperado; V de Cramér = 0,07).
- **Por eso ningún modelo supera al azar en prueba**, tampoco la red. No es un error de código: el
  **control positivo** muestra que con señal real el mismo código separa claramente los modelos.
- **Desempate:** todos los modelos suman un ruido de 1e-6 a los puntajes. Sin él, los empates
  favorecen los ids bajos y la métrica cambia sin que el modelo aprenda nada.
- **Partición:** no se parte por tiempo porque `VisitDate` solo tiene 3 valores asignados en ciclo.

## Qué versionar

`outputs/datos/` (datos procesados), `outputs/splits/`, `outputs/figures/`, los `.csv`/`.json` de
resultados, `outputs/runs/dos_torres/modelo.pt` y los `top*.npy` / `usuarios*.npy` (pequeños; con
ellos `evaluar.py` y `negocio.py` regeneran las figuras sin reentrenar). Como `.gitignore` excluye
`*.pt`, `*.npy` y `outputs/runs/`, se agregan con `git add -f`. `outputs/demo/` no se versiona.
