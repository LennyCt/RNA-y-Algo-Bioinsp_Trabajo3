# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

Redes neuronales y algoritmos bioinspirados · Universidad Nacional de Colombia, Facultad de Minas · 2026-02

**Reporte técnico:** <https://lennyct.github.io/RNA-y-Algo-Bioinsp_Trabajo3/>

| Módulo | Problema | Carpeta |
|---|---|---|
| 1 | Pronóstico de demanda y planeación de la operación | `models/modulo1/` |
| 2 | Clasificación de conducción distractiva | `models/modulo2/` |
| 3 | Recomendación de destinos de viaje | `models/modulo3/` |
| App | Aplicación web que integra los tres módulos | `app/` |

## 1. Entorno virtual (uno solo para los tres módulos)

Todo el equipo usa **el mismo entorno**, creado en la raíz del repositorio como `.venv/`.

Requisitos:
- **Python 3.12** (versión del equipo). **No usen 3.13 ni 3.14**, ni el Python de
  MSYS2/UCRT64 (`pacman`), porque PyTorch no se instala ahí.
- **PyTorch 2.7.1 compilado con CUDA 12.8 (`cu128`)**. Es obligatorio para las GPU
  RTX serie 50 (Blackwell, `sm_120`), que no funcionan con versiones anteriores; también
  funciona con las RTX 20/30/40.
- Driver NVIDIA reciente (`nvidia-smi` debe reportar CUDA 12.8 o superior).

> **OneDrive:** no creen el `.venv` (3–5 GB, decenas de miles de archivos) dentro de una
> carpeta sincronizada por OneDrive. Lo ideal es clonar el repo fuera de OneDrive
> (p. ej. `C:\proyectos\`). Si no es posible, creen el entorno fuera, p. ej. `C:\venvs\rna-t3`.

### Ver qué Python tienen (Windows)

```bash
py -0
```
Si no aparece ninguna 3.12, instálenla con `winget install Python.Python.3.12` (PowerShell)
o desde python.org, y vuelvan a abrir la terminal.

### Crear y activar

**Windows — Git Bash / MSYS2 UCRT64**
```bash
py -3.12 -m venv .venv
# Si la 3.12 que tienen es la de uv/Astral (aparece como "Astral/CPython3.12.x" en py -0):
#   py -V:Astral/CPython3.12.15 -m venv .venv
source .venv/Scripts/activate
export PYTHONUTF8=1        # evita errores con tildes en la consola
```

**Windows — PowerShell**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Si PowerShell bloquea el script:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Linux / macOS**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Al activarlo, el prompt muestra `(.venv)`. Comprueben con `python --version` que diga
`3.12.x`. Para salir: `deactivate`.

### Instalar dependencias

El orden importa: **primero PyTorch**, porque la versión correcta depende de la máquina.

```bash
python -m pip install --upgrade pip

# 1) PyTorch — elijan UNA línea
#    GPU NVIDIA (recomendado, obligatorio para RTX 50xx):
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
#    GPU antigua (GTX 10xx o anteriores): use cu126 en lugar de cu128
#    Solo CPU (o macOS):
pip install torch==2.7.1 torchvision==0.22.1

# 2) Todo lo demás
pip install -r requirements.txt
```

### Verificar

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); print(torch.cuda.get_arch_list()); print(torch.ones(1).cuda()*2)"
```

Debe imprimir `2.7.1+cu128 True <su GPU>`, una lista que incluya la arquitectura de su
GPU (`sm_120` para RTX 50xx) y `tensor([2.], device='cuda:0')`.

Si aparece *"... with CUDA capability sm_120 is not compatible with the current PyTorch
installation"* o *"no kernel image is available"*, tienen una versión vieja de PyTorch:

```bash
pip uninstall -y torch torchvision
pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

### Usarlo en VS Code / Jupyter

- VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.
- Jupyter: `python -m ipykernel install --user --name rna-t3 --display-name "RNA Trabajo 3"`.

### Reglas del equipo

- `.venv/` **no se sube** al repositorio (debe estar en `.gitignore`).
- Si alguien agrega un paquete: lo instala con versión fija, lo añade a `requirements.txt`
  y lo menciona en el commit (`deps: agrega X==1.2.3 para ...`).
- Antes de la sustentación: `pip freeze > requirements-lock.txt` y prueben en un clon limpio,
  en una máquina distinta, siguiendo solo este README.

## 2. Datos

Los datos crudos de los módulos 1 y 2 son grandes y se trabajan en local; no dependen de
internet una vez descargados. Estructura esperada:

```
data/
├── Multi-Class Driver Behavior Image Dataset/
│   └── Multi-Class Driver Behavior Image Dataset/
│       ├── other_activities/  safe_driving/  talking_phone/  texting_phone/  turning/
├── supertransporte_despachos/                      # módulo 1 (ver models/modulo1/README.md)
│   ├── rutas_ranking.csv                           # descargar_datos.py ranking
│   ├── actividad_terminales.csv                    # descargar_datos.py actividad
│   ├── despachos_pasajeros_carretera.csv           # descargar_datos.py rutas (rutas elegidas)
│   └── despachos_pasajeros_carretera_muestra.csv   # primeras 1.000 filas (formato)
├── divipola/                                       # módulo 1, opcional (DANE)
│   └── divipola_municipios_dane.csv
└── travel_recommendation/                         # módulo 3, opcional (Kaggle, 4 CSV); los datos
                                                    # procesados ya están en models/modulo3/outputs/datos/
```

Las versiones procesadas que usan los modelos se guardan dentro de cada módulo
(`models/moduloN/outputs/`), según indica el README de cada uno.

## 3. Ejecución

Todos los comandos se lanzan **desde la raíz del repositorio** con el entorno activado.
Cada módulo tiene su propio README con el orden de ejecución y el comando de demostración
(< 2 minutos):

- Módulo 1: [`models/modulo1/README.md`](models/modulo1/README.md) — demo: `python models/modulo1/demo.py`
- Módulo 2: [`models/modulo2/README.md`](models/modulo2/README.md) — demo: `python models/modulo2/demo.py`
- Módulo 3: [`models/modulo3/README.md`](models/modulo3/README.md) — demo: `python models/modulo3/demo.py`
  (experimento completo en ~2 min de CPU: `python models/modulo3/pipeline.py`)

### Aplicación web (un solo comando)

```bash
streamlit run app/app.py
```

Usa los modelos guardados de los tres módulos, sin reentrenar. Instrucciones para publicarla en
Streamlit Community Cloud: [`app/README.md`](app/README.md).

### Modelos guardados

Los modelos finales se versionan (con `git add -f`, porque `.gitignore` excluye `outputs/runs/`):

| Módulo | Archivo | Origen |
|---|---|---|
| 1 | `models/modulo1/outputs/runs/mlp/modelo.pt` y `runs/seq/modelo.pt` | `train.py` con `outputs/search/<red>/mejor_config.yaml`, semilla 42, reentrenados en CPU |
| 2 | `models/modulo2/outputs/runs/finetune/modelo.pt` | `train.py --model finetune` con `outputs/search/finetune/mejor_config.yaml`, semilla 42, reentrenado en CPU |
| 3 | `models/modulo3/outputs/runs/dos_torres/modelo.pt` | `pipeline.py` |

Los modelos de los módulos 1 y 2 se reentrenaron en CPU con la misma configuración y semilla porque
los originales (GPU) no estaban en el repositorio. MASE de prueba del MLP: 0,868 (0,889 en GPU);
F1 macro de prueba del ajuste fino: 0,881 (0,898 en GPU). Si el equipo tiene los modelos originales,
basta con reemplazar estos archivos. Las métricas cambian un poco por el hardware
(sección 8 del reporte), dentro del rango de las 30 semillas. Las tablas y figuras del reporte son
las de las corridas originales.

## 4. Semillas

Semilla global por defecto: `42` (en el `config.yaml` de cada módulo). Las 30 corridas
independientes usan las semillas `0` a `29`.
