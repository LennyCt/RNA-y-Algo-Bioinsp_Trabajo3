# Aplicación web

Integra los tres módulos con los **modelos guardados** del repositorio (no reentrena nada):

| Página | Qué permite | Modelo que usa |
|---|---|---|
| Demanda y operación | elegir una ruta; ver el pronóstico a 30 días con su banda hasta el P90; ver vehículos, conductores en servicio y plantilla; cambiar ocupación objetivo, cuantil (media o P90), horas de operación, jornada máxima y ausentismo | `models/modulo1/outputs/runs/mlp/modelo.pt` |
| Conducción distractiva | subir una imagen (o elegir una de prueba); ver la clase, la probabilidad de cada clase, la alerta según el umbral elegido y el mapa Grad-CAM | `models/modulo2/outputs/runs/finetune/modelo.pt` |
| Recomendación de destinos | elegir un usuario existente (con su historial) o crear un perfil desde la lista de preferencias; ver los K destinos recomendados | `models/modulo3/outputs/runs/dos_torres/modelo.pt` |

## Levantarla localmente (un solo comando)

Desde la raíz del repositorio, con el entorno del [README principal](../README.md) activado:

```bash
streamlit run app/app.py
```

Se abre en <http://localhost:8501>. La primera carga de cada página tarda unos segundos (lee el
modelo); después queda en memoria.

## Publicarla (Streamlit Community Cloud, gratis)

1. Entren a <https://share.streamlit.io> con la cuenta de GitHub dueña del repositorio.
2. *Create app* → *Deploy a public app from GitHub* → repositorio `LennyCt/RNA-y-Algo-Bioinsp_Trabajo3`,
   rama `main`, archivo principal `app/app.py`.
3. En *Advanced settings* elijan **Python 3.12**. Las dependencias salen de `app/requirements.txt`
   (PyTorch en versión CPU).
4. Copien el enlace publicado en `app/enlaces.yaml`, en `docs/index.md` y en el encabezado del reporte.

Los enlaces a los videos se editan en `app/enlaces.yaml`, sin tocar el código.

## Detalles de implementación

- `aislamiento.py`: los tres módulos tienen archivos con el mismo nombre (`common.py`,
  `inferencia.py`, ...). Cada módulo se importa aislado para que no se pisen entre sí.
- Para perfiles nuevos, la página de recomendación usa por defecto la **regla por preferencias
  declaradas**, que es la estrategia que recomienda el reporte (sección 5.9). La red de dos torres
  se puede elegir para compararla.
