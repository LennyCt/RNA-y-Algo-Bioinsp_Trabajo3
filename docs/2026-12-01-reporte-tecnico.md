---
layout: post
title: "Redes neuronales para series de tiempo, imágenes y recomendación en una empresa de transporte"
date: 2026-12-01
excerpt: "Reporte técnico del Trabajo 3: pronóstico de demanda y flota, conducción distractiva y recomendación de destinos."
---

<script>
  window.MathJax = { tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]] } };
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>

**Equipo:** PENDIENTE · **Curso:** Redes neuronales y algoritmos bioinspirados, 2026-02 ·
**Repositorio:** PENDIENTE · **Aplicación:** PENDIENTE · **Video:** PENDIENTE

> Estado del documento: el Módulo 1 está redactado con los resultados de la corrida completa
> (búsqueda de hiperparámetros y 30 semillas). Los módulos 2 y 3 y las secciones comunes marcadas
> como PENDIENTE se completan después. Los valores marcados **[VERIFICAR]** deben confirmarse con
> la fuente primaria antes de entregar.

* TOC
{:toc}

# 1. Introducción

Una empresa de transporte intermunicipal de pasajeros necesita saber cuántas personas viajarán en
sus rutas y con qué recursos atenderlas, detectar conductores que manejan distraídos y sugerir
destinos de viaje a sus clientes. Este reporte resuelve los tres problemas con redes neuronales, las
compara con modelos de referencia en condiciones equivalentes y traduce los resultados en decisiones
de negocio.

# 2. Fundamentación matemática común

PENDIENTE: neurona artificial, funciones de activación usadas (ReLU, GELU, softplus, exponencial,
sigmoide y tanh dentro de la GRU), *backpropagation*, ecuaciones de actualización de AdamW
(Loshchilov y Hutter, 2019) y técnicas de regularización (dropout, decaimiento de pesos y parada
temprana). Se escribe una sola vez para los tres módulos.

# 3. Módulo 1: pronóstico de demanda y planeación de la operación

## 3.1 Caso de uso

El pronóstico lo usa el área de **programación de despachos** de la empresa. Cada semana, con la
información disponible hasta ese día $$t$$, prepara el plan de los 30 días siguientes
($$t+1, \dots, t+30$$): cuántos despachos programar por ruta y por día, cuántos vehículos tener
disponibles (propios, arrendados o por convenio) y cuántos conductores programar. Un pronóstico que
se queda corto deja pasajeros en la terminal; uno que se pasa deja vehículos y conductores ociosos.

En el momento de la decisión solo se conocen los pasajeros registrados hasta $$t$$ y el calendario
(días de la semana, festivos, puentes, Semana Santa, temporadas escolares), que se conoce con años
de anticipación. Ninguna variable del modelo usa información posterior a $$t$$. La evaluación
imita ese uso: un pronóstico de 30 días cada 7 días (origen rodante).

## 3.2 Datos

Se usó el conjunto *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de
pasajeros por carretera* (Superintendencia de Transporte, 2026), publicado en datos.gov.co. Reúne
los despachos reportados por las terminales de transporte habilitadas del país desde el 1 de enero
de 2021. El conjunto completo tiene unos 49,2 millones de registros, así que no se descargó entero:
con la API SODA se ordenaron las rutas por pasajeros (agregando en el servidor) y se descargaron
los registros crudos solo de las rutas elegidas, en bloques de fechas (`descargar_datos.py`).

**Tabla 1.** Variables del conjunto y su significado según el diccionario de datos.

| Variable | Significado (diccionario) | Lo que traen los datos |
|---|---|---|
| `terminal` | Sede de la terminal desde donde se realizan y reportan los despachos | Texto, p. ej. `T.T. DE CALI` |
| `clase_vehiculo` | Identificador numérico dado por el RUNT | **Texto** (`BUS`, `BUSETA`, `MICROBUS`, `CAMIONETA`, `AUTOMOVIL`) |
| `nivel_servicio` | 1 Básico-corriente, 2 Lujo, 3 Corriente directo | **Texto** (`BASICO`, `LUJO`) |
| `municipio_origen_ruta` | Código DIVIPOLA del municipio de origen | Código de 5 dígitos |
| `municipio_destino_ruta` | Código DIVIPOLA **del departamento** de destino | **Código de municipio** de 5 dígitos |
| `fecha_despacho` | Fecha del despacho (DD/MM/YYYY) | **Formato ISO** (`2022-06-14T00:00:00.000`) |
| `hora_despacho` | Hora 24 h (hh) | `00` a `23` |
| `tipo_despacho` | 1 = en origen, 2 = en tránsito | **Texto** (`ORIGEN`, `TRANSITO`) |
| `despachos` | Vehículos que salen desde la terminal | Entero |
| `pasajeros` | Pasajeros que abordaron desde la terminal | Entero |

*Fuente:* elaboración propia a partir del diccionario de datos de Superintendencia de Transporte (2026).
Las cuatro diferencias en negrita se documentan como inconsistencias entre el diccionario y los datos.

Los municipios se identifican con la codificación DIVIPOLA del DANE. PENDIENTE: citar la tabla
oficial del DANE y cargarla en `data/divipola/` para mostrar los nombres de los municipios.

**Tabla 2.** Registros descargados y usados.

| Concepto | Valor |
|---|---|
| Registros descargados (6 rutas principales y sus regresos, tipo `ORIGEN`) | 3.021.939 |
| Variables | 10 |
| Duplicados exactos eliminados | 1.365.542 (45,2 %) |
| Registros usados | 1.656.397 |
| Registros con despachos y cero pasajeros (se conservan) | 603.062 (20,0 %) |
| Registros con más pasajeros por despacho que la capacidad de la clase | 10.211 (0,34 %) |
| Periodo de las series | 2021-01-01 a 2026-03-28 (1.913 días) |

*Fuente:* elaboración propia con datos de Superintendencia de Transporte (2026).

**Inconsistencias encontradas en los datos.**

- **Duplicados exactos (45,2 %).** Ninguna combinación terminal–clase–nivel–ruta–fecha–hora–tipo
  aparece repetida con valores distintos, y la columna `despachos` ya agrega varios despachos en
  una fila. Por eso se interpretan como duplicación en la carga y se eliminan.
- **Huecos de reporte.** Entre enero y diciembre de 2024 casi ninguna terminal reportó despachos de
  origen. En diciembre de 2025 el reporte está incompleto: cerca del 8 % del volumen de un mes
  normal. Los datos terminan a comienzos de abril de 2026.
- **Códigos sospechosos.** La segunda ruta con más pasajeros en 2025 aparece como `76001-47570`:
  origen en Cali y destino con un código del departamento del Magdalena (`47`). Se excluyó del
  análisis por ser un probable error de codificación (PENDIENTE: confirmarlo con la tabla DIVIPOLA).
- **Regreso ausente.** Para 2 de las 4 parejas de rutas analizadas, el municipio de destino no
  tiene registros `ORIGEN`. Probablemente allí no hay una terminal habilitada que reporte.

**Tabla 3.** Rutas analizadas.

| Ruta (DIVIPOLA) | Descripción **[VERIFICAR con DIVIPOLA]** | Pasajeros/día (media) | Clase dominante | Regreso en los datos |
|---|---|---|---|---|
| 50001-11001 | Villavicencio → Bogotá | 1.960 | BUS | Sí |
| 11001-50001 | Bogotá → Villavicencio | 1.108 | MICROBUS | Sí |
| 66001-63001 | Pereira → Armenia | 1.582 | MICROBUS | Sí |
| 63001-66001 | Armenia → Pereira | 985 | MICROBUS | Sí |
| 05001-05615 | Medellín → Rionegro | 2.042 | BUS | No |
| 63001-63401 | Armenia → La Tebaida | 1.390 | BUSETA | No |

*Fuente:* elaboración propia con datos de Superintendencia de Transporte (2026).

Criterio de selección: las rutas con más pasajeros en 2025 (ranking agregado en el servidor) y su
sentido de regreso, excluyendo las rutas con códigos inconsistentes o con un cambio de nivel
estructural (`11001-25740` tenía 241 días en cero y una razón varianza/media de 693).

## 3.3 Construcción de las series

**Variable objetivo.** $$y_{r,t}$$: pasajeros que abordan en la terminal de origen de la ruta
$$r$$ (origen–destino DIVIPOLA) el día $$t$$, sumando todos los registros `ORIGEN` de ese día,
de todas las clases de vehículo, niveles de servicio y horas.

**Días sin registros.** Se distinguen dos casos con un archivo auxiliar de actividad diaria por
terminal (`descargar_datos.py actividad`):

1. Si la terminal de origen reportó otras rutas ese día pero no esta, la ruta tuvo **0 pasajeros**.
2. Si la terminal no reportó nada, o reportó menos del 30 % de su mediana de registros diarios,
   es una **falla de reporte**. El día se imputa con la mediana del mismo día de la semana en las 4
   semanas previas, se marca, y no entra en la pérdida ni en las métricas. Los pronósticos cuya
   ventana de salida tiene más del 20 % de días imputados se descartan (en entrenamiento también se
   exige que la ventana de entrada esté limpia).

Así se trataron todo 2024 (366 días) y diciembre de 2025 (32 días) en las 6 rutas. Además, entre el
28 de abril y comienzos de mayo de 2021 hay varias rutas con caídas de 7 a 9 días que coinciden con
el paro nacional de 2021 (PENDIENTE: citar fuente). Ahí no falla el reporte: la caída es real, pero
excepcional y no predecible con 30 días de anticipación, así que también se excluye del entrenamiento.

**Datos anómalos.** Los despachos con cero pasajeros se conservan: el vehículo salió y simplemente
no abordó nadie en la terminal. Los registros con más pasajeros por despacho que la capacidad de la
clase se marcan. Los días atípicos se detectan con una puntuación robusta sobre
$$\log(1+y)$$ frente a la mediana móvil de 28 días (umbral 5 MAD), excluyendo festivos y
temporadas. Se marcan pero no se modifican.

## 3.4 Análisis descriptivo

![Figura 1]({{ '/assets/m1/m1_series_rutas.png' | relative_url }})

*Figura 1.* Pasajeros por día de las seis rutas analizadas, con la media móvil de 7 días, los días
imputados y los atípicos. *Fuente:* elaboración propia con datos de Superintendencia de Transporte (2026).

![Figura 2]({{ '/assets/m1/m1_mensual.png' | relative_url }})

*Figura 2.* Pasajeros por mes y periodo de recuperación posterior a la pandemia. *Fuente:* elaboración propia.

![Figura 3]({{ '/assets/m1/m1_descomposicion_50001-11001.png' | relative_url }})

*Figura 3.* Descomposición MSTL (Bandara et al., 2021) de $$\log(1+y)$$ en tendencia,
estacionalidad semanal, estacionalidad anual y residuo para Villavicencio → Bogotá, en el tramo
continuo más largo sin huecos (2021–2023). *Fuente:* elaboración propia.

![Figura 4]({{ '/assets/m1/m1_dia_semana.png' | relative_url }})

*Figura 4.* Demanda relativa por día de la semana (1 = promedio de la ruta). *Fuente:* elaboración propia.

La razón varianza/media de las series diarias va de 25 (Armenia → Pereira) a 353
(Villavicencio → Bogotá); en una distribución de Poisson sería 1. Los conteos están fuertemente
sobredispersos, lo que se tiene en cuenta en la elección de la pérdida (sección 3.7).

**Hipótesis.** Para cada ruta se ajustó un GLM binomial negativo (Cameron y Trivedi, 2013):

$$
\log \mathbb{E}[y_t] = \beta_0 + \sum_{d=1}^{6} \beta_d\,\mathbb{1}[\text{dow}_t = d]
+ \sum_{j} \gamma_j\, x_{j,t} + \delta\, t + \alpha_1 \sin\tfrac{2\pi\,\text{doy}_t}{365{,}25}
+ \alpha_2 \cos\tfrac{2\pi\,\text{doy}_t}{365{,}25}
$$

donde $$x_{j,t}$$ son indicadores de festivo, fin de semana largo, día previo a un festivo,
Semana Santa, fin de año, vacaciones escolares, receso de octubre y recuperación de la pandemia.
Cada hipótesis se contrasta con una prueba de razón de verosimilitudes (modelo completo frente al
modelo sin ese término) y se considera confirmada si $$p < 0{,}05$$ y la razón de tasas
$$\text{IRR} = e^{\gamma_j}$$ va en la dirección esperada.

**Tabla 4.** Hipótesis confirmadas (número de rutas de 6).

| Hipótesis | Dirección esperada | Confirmada en |
|---|---|---|
| El día de la semana cambia la demanda | ≠ | 6 |
| Recuperación tras la pandemia (2021 menor) | − | 6 |
| Vacaciones escolares | + | 5 |
| Fin de semana largo (puente) | + | 4 |
| Semana Santa | + | 4 |
| Receso escolar de octubre | + | 3 |
| Día previo a un festivo | + | 2 |
| Fin de año | + | 2 |
| Festivo | + | 1 |

*Fuente:* elaboración propia (`outputs/descriptivo/hipotesis.csv`).

![Figura 5]({{ '/assets/m1/m1_efectos_calendario.png' | relative_url }})

*Figura 5.* Razón de tasas (IRR) con intervalo de confianza del 95 % de cada variable de
calendario, por ruta. Valores mayores que 1 aumentan la demanda. *Fuente:* elaboración propia.

Se confirman el día de la semana, la recuperación tras la pandemia y las vacaciones escolares. Los
festivos y el fin de año se confirman en pocas rutas por dos razones. Primero, varias rutas son de
viajes diarios al trabajo (Medellín → Rionegro, Armenia → La Tebaida, Pereira ↔ Armenia): en un
festivo la demanda **baja**, porque la gente no va a trabajar, y la prueba cuenta ese efecto como
no confirmado aunque exista. Segundo, las variables se superponen: el fin de año (15 de diciembre a
15 de enero) cae dentro de las vacaciones escolares, y los festivos casi siempre forman parte de un
puente, así que el modelo reparte el efecto entre ellas. PENDIENTE: comentar el signo del IRR por
ruta a partir de la Figura 5.

## 3.5 Variables exógenas

Todas las variables exógenas son de calendario y se conocen con años de anticipación:

- **Festivos:** calculados con la Ley 51 de 1983, que traslada varios festivos al lunes siguiente
  (Congreso de la República de Colombia, 1983), y con la fecha de Pascua.
- **Puentes y días previos:** derivados de los festivos.
- **Semana Santa** (domingo de Ramos a domingo de Resurrección).
- **Temporadas:** fin de año, vacaciones escolares **[VERIFICAR]** y receso de octubre **[VERIFICAR]**.
- **Calendario anual:** armónicos del día del año.

El calendario generado queda guardado en el repositorio (`outputs/datos/calendario.csv`).

## 3.6 Partición y modelos de referencia

**Tabla 5.** Partición temporal.

| Conjunto | Periodo | Orígenes de pronóstico |
|---|---|---|
| Entrenamiento | 2021-01-01 a 2025-07-01 | uno por día, excluyendo los que tocan huecos de reporte |
| Validación | 2025-07-02 a 2025-10-29 | uno por día |
| Prueba | 2025-10-30 a 2026-03-28 | uno cada 7 días (origen rodante, horizonte de 30 días) |

*Fuente:* elaboración propia.

La prueba incluye el regreso de fin de año (1 a 15 de enero de 2026) y los puentes de noviembre,
enero y marzo. Los pronósticos cuyo horizonte cae sobre diciembre de 2025 se descartan por el
reporte incompleto.

Los tres modelos de referencia usan la misma partición y los mismos orígenes que las redes:

- **Ingenuo estacional:** $$\hat y_{t+h} = y_{t+h-7\lceil h/7\rceil}$$, el mismo día de la última
  semana observada.
- **Regresión lineal:** un GLM de Poisson log-lineal directo, uno por horizonte (30 modelos), con
  rezagos, el calendario del día objetivo y la ruta.
- **Holt-Winters:** tendencia amortiguada y estacionalidad semanal sobre $$\log(1+y)$$, reajustado
  en cada origen (Winters, 1960; Gardner y McKenzie, 1985).

Su P90 es el cuantil 0,9 de los residuos de validación por ruta y tramo de horizonte.

## 3.7 Redes neuronales

Las dos redes pronostican los 30 días a la vez (pronóstico directo) y son **globales**: un solo
modelo para las 6 rutas, con un *embedding* de la ruta. Se eligió un modelo global porque se
dispone de pocas series y así cada ruta aprende de los patrones de las demás.

- **MLP:** entrada $$[\,y_{t-L+1:t}/s_r \;|\; \text{calendario}_{t+1:t+30} \;|\; e_r\,]$$, capas
  densas y una cabeza de salida.
- **Secuencial (GRU; Cho et al., 2014):** codifica la secuencia de $$L$$ días
  $$[\,y_\tau/s_r,\ \text{calendario}_\tau\,]$$; su último estado oculto se concatena con el
  calendario futuro y el embedding, y pasa por una cabeza densa. Ecuaciones de la GRU:

$$
\begin{aligned}
z_\tau &= \sigma(W_z x_\tau + U_z h_{\tau-1} + b_z) \\
r_\tau &= \sigma(W_r x_\tau + U_r h_{\tau-1} + b_r) \\
\tilde h_\tau &= \tanh\!\big(W_h x_\tau + U_h (r_\tau \odot h_{\tau-1}) + b_h\big) \\
h_\tau &= (1 - z_\tau) \odot h_{\tau-1} + z_\tau \odot \tilde h_\tau
\end{aligned}
$$

**Cabeza de salida.** Para cada día $$h$$ produce la media $$\mu_h = s_r\, e^{o_h}$$ y el
cuantil alto $$q_h = \mu_h + s_r\,\text{softplus}(d_h)$$. Aquí $$s_r$$ es la media de
entrenamiento de la ruta. Por construcción $$q_h \ge \mu_h$$, así que la media y el P90 no se cruzan.

**Pérdida.** La variable objetivo es un conteo, así que la pérdida puntual se deriva de una
verosimilitud de conteos. Con $$y \sim \text{Poisson}(\mu)$$,
$$-\log p(y\mid\mu) = \mu - y\log\mu + \log y!$$. Restando su mínimo (alcanzado en $$\mu = y$$)
queda la mitad de la devianza de Poisson, que vale 0 en un ajuste perfecto:

$$
\ell_{\text{Pois}}(y,\mu) = y\log\frac{y}{\mu} - (y-\mu) \;\ge 0 .
$$

Como alternativa para la sobredispersión se probó la binomial negativa NB2 ($$\text{Var} = \mu + \alpha\mu^2$$),
que se usa también en DeepAR (Salinas et al., 2020):

$$
-\log p(y\mid\mu,\alpha) = -\log\Gamma(y+\alpha^{-1}) + \log\Gamma(\alpha^{-1}) + \log y!
- \alpha^{-1}\log\frac{1}{1+\alpha\mu} - y\log\frac{\alpha\mu}{1+\alpha\mu}.
$$

El cuantil $$\tau = 0{,}9$$ se estima con la pérdida pinball (Koenker y Bassett, 1978),
$$\rho_\tau(y,q) = \max\{\tau(y-q),\,(\tau-1)(y-q)\}$$. Esta pérdida es la log-verosimilitud
negativa, salvo constantes, de una distribución de Laplace asimétrica con posición $$q$$ (Yu y
Moyeed, 2001), y su minimizador es el cuantil $$\tau$$ de $$y$$. La pérdida total es
$$\ell_{\text{puntual}}/s_r + \rho_\tau/s_r$$, promediada sobre los días válidos. Dividir por
$$s_r$$ evita que las rutas grandes dominen el gradiente.

**Búsqueda de hiperparámetros.** Se hizo una búsqueda aleatoria (Bergstra y Bengio, 2012) de 30
configuraciones por red, de hasta 80 épocas cada una con parada temprana, eligiendo por el MASE de
validación. La búsqueda aleatoria explora mejor que una rejilla cuando pocos hiperparámetros
importan. El espacio de búsqueda incluyó:

- longitud de la ventana (14, 28, 56 días);
- capas y unidades;
- tipo de celda secuencial (LSTM, GRU o CNN-1D);
- dropout, decaimiento de pesos, optimizador (AdamW, SGD) y tasa de aprendizaje;
- pérdida (Poisson o binomial negativa).

![Figura 6]({{ '/assets/m1/m1_busqueda_mlp.png' | relative_url }})

*Figura 6.* MASE de validación de las 30 configuraciones del MLP (en rojo, la elegida). *Fuente:* elaboración propia.

![Figura 7]({{ '/assets/m1/m1_busqueda_seq.png' | relative_url }})

*Figura 7.* MASE de validación de las 30 configuraciones de la red secuencial. *Fuente:* elaboración propia.

**Configuraciones elegidas:**
- **MLP:** ventana de 14 días, una capa de 64 unidades con GELU, dropout 0,2, Poisson, AdamW con
  tasa de aprendizaje 0,003, sin decaimiento de pesos.
- **Secuencial:** GRU de 128 unidades, ventana de 28 días, dropout 0,2, Poisson, AdamW con tasa de
  aprendizaje 0,001.

Todas las configuraciones con SGD quedaron entre 1,15 y 1,35 de MASE: con este presupuesto de
épocas no convergen. Las arquitecturas grandes no ganaron.

PENDIENTE: Figura con el diagrama de la arquitectura de cada red final (capas, dimensiones,
activaciones y parámetros entrenables).

![Figura 8]({{ '/assets/m1/m1_curvas_mlp.png' | relative_url }})

*Figura 8.* Curvas de aprendizaje del MLP final. La línea punteada marca la época que se conservó
por parada temprana. *Fuente:* elaboración propia.

![Figura 9]({{ '/assets/m1/m1_curvas_seq.png' | relative_url }})

*Figura 9.* Curvas de aprendizaje de la red secuencial final. *Fuente:* elaboración propia.

## 3.8 Evaluación

**Métricas.** Para la ruta $$r$$ con $$n$$ pares (origen, horizonte) válidos:

$$
\text{MAE} = \frac{1}{n}\sum |y-\hat y|,\quad
\text{RMSE} = \sqrt{\frac{1}{n}\sum (y-\hat y)^2},\quad
\text{MASE} = \frac{\text{MAE}}{\frac{1}{T-7}\sum_{t=8}^{T}|y_t - y_{t-7}|}
$$

El denominador del MASE es el error del ingenuo estacional dentro del periodo de entrenamiento
(Hyndman y Koehler, 2006). La **cobertura** es $$\frac{1}{n}\sum \mathbb{1}[y \le \hat q_{0,9}]$$,
idealmente 0,9, y la **pérdida cuantílica** es la media de $$\rho_{0,9}(y, \hat q_{0,9})$$.
Los valores agregados son el promedio de las rutas.

**Tabla 6.** Comparación en prueba. Para las redes: media ± desviación estándar en 30 semillas
(Tabla 7); las referencias son deterministas.

| Modelo | MASE | MAE | RMSE | Cobertura P90 | Pérdida cuantílica | MASE validación | Parámetros | Configuraciones | Tiempo total (s) |
|---|---|---|---|---|---|---|---|---|---|
| Ingenuo estacional | 1,187 | 334,9 | 447,2 | 0,93 | 79,6 | 1,330 | 0 | 1 | 0,2 |
| Holt-Winters | 0,983 | 276,5 | 373,9 | 0,93 | 69,7 | 1,084 | 78 | 1 | 11,5 |
| Regresión lineal | 0,903 | 243,9 | 340,9 | 0,92 | 61,5 | **0,941** | 2.430 | 12 | 31,5 |
| MLP | 0,870 ± 0,016 | 240,5 ± 3,8 | 337,3 ± 4,7 | 0,90 ± 0,02 | 62,5 ± 2,3 | 0,965 | 39.700 | 30 | 140,1 |
| Secuencial (GRU) | **0,867 ± 0,018** | **238,9 ± 3,7** | **335,5 ± 3,8** | 0,90 ± 0,02 | 61,5 ± 1,3 | 0,970 | 104.212 | 30 | 189,9 |

*Fuente:* elaboración propia (`outputs/comparacion/tabla_modelos.csv` y `runs/seeds_*/resumen.json`).
El tiempo total suma la búsqueda y el entrenamiento final en GPU.

**Tabla 7.** Variabilidad de las redes en 30 semillas (MASE de prueba).

| Red | Media | Desviación estándar | Mínimo | Máximo | Semillas con MASE menor que la regresión lineal (0,903) |
|---|---|---|---|---|---|
| MLP | 0,870 | 0,016 | 0,841 | 0,923 | 29 de 30 |
| Secuencial (GRU) | 0,867 | 0,018 | 0,824 | 0,900 | 30 de 30 |

*Fuente:* elaboración propia.

![Figura 10]({{ '/assets/m1/m1_semillas.png' | relative_url }})

*Figura 10.* MASE de prueba de las redes en 30 semillas (cajas) frente a las referencias
deterministas (líneas). *Fuente:* elaboración propia.

**Tabla 8.** MASE de prueba por tramo de horizonte.

| Modelo | Días 1–7 | Días 8–14 | Días 15–30 |
|---|---|---|---|
| Ingenuo estacional | 1,113 | 1,208 | 1,211 |
| Holt-Winters | 0,915 | 0,939 | 1,032 |
| Regresión lineal | 0,920 | 0,909 | 0,894 |
| MLP (media de 30 semillas) | 0,881 | 0,844 | 0,877 |
| Secuencial (media de 30 semillas) | 0,883 | 0,840 | 0,873 |

*Fuente:* elaboración propia.

![Figura 11]({{ '/assets/m1/m1_error_horizonte.png' | relative_url }})

*Figura 11.* MASE de prueba por día de horizonte, para cada modelo. *Fuente:* elaboración propia.

![Figura 12]({{ '/assets/m1/m1_pronostico_rutas.png' | relative_url }})

*Figura 12.* Pronóstico de la mejor red y de la mejor referencia frente a la demanda real, con la
banda hasta el P90, desde el origen del 31 de diciembre de 2025 (regreso de fin de año sombreado).
*Fuente:* elaboración propia.

**Lectura de los resultados.**

- **Mejora pequeña pero estable.** Las redes mejoran a la regresión lineal en cerca de 4 % de MASE
  y 2 % de MAE. Es estable entre semillas: la GRU le gana a la regresión lineal en las 30 y el MLP
  en 29.
- **En validación ganó la regresión lineal** (0,941 frente a 0,965 y 0,970). La ventaja de las
  redes tiene el mismo tamaño que la diferencia entre periodos, así que no es robusta.
  PENDIENTE (opcional): prueba de Diebold y Mariano (1995) por origen.
- **El horizonte casi no degrada el error** en los modelos con calendario. La señal principal es el
  calendario, conocido de antemano, y no los rezagos. Holt-Winters, que no usa calendario, sí
  empeora en los días 15 a 30.
- **El P90 de las redes está mejor calibrado:** cubre 0,90, el valor nominal. Las referencias
  cubren entre 0,92 y 0,93, es decir, su banda es más ancha.

## 3.9 Preguntas de negocio

Los parámetros operativos están en `config.yaml` (`operacion`). Capacidad por clase de vehículo,
ocupación objetivo de 0,85, 18 horas de operación, 0,5 h de alistamiento por salida y tiempos de
viaje por ruta **[VERIFICAR todos]**.

**1. Dimensionamiento de flota.** Para cada par de rutas $$A\to B$$, $$B\to A$$ y cada día $$d$$:

$$
\begin{aligned}
\text{despachos}_{AB,d} &= \left\lceil \frac{\hat D_{AB,d}}{C\,\rho} \right\rceil, \qquad
\text{ciclo} = 2\,(t_{\text{viaje}} + t_{\text{alist}}), \qquad
v = \left\lfloor \frac{H_{\text{op}}}{\text{ciclo}} \right\rfloor \\
\text{vehículos}_d &= \left\lceil \frac{\max(\text{despachos}_{AB,d},\ \text{despachos}_{BA,d})}{v} \right\rceil
\end{aligned}
$$

- $$C$$ es la capacidad de la clase dominante de la ruta.
- $$\rho$$ es la ocupación objetivo: un margen frente a la variabilidad dentro del día.
- $$v$$ es el número de vueltas completas (ida y regreso) que un vehículo hace en $$H_{\text{op}}$$ horas.

Cada vuelta lleva un despacho en cada sentido, así que manda el sentido más cargado. Cuando el
regreso no está en los datos, se supone simétrico (limitación, sección 3.10).

Con el P90 del MLP, desde el 28 de marzo de 2026, los próximos 30 días requieren **2.411
vehículos-día**, con un máximo de **93 vehículos** en un día. Si la demanda real es 10 % menor o
mayor, los vehículos-día pasan a 2.176 (−9,7 %) o 2.651 (+10,0 %). El parámetro más influyente es
la **ocupación objetivo**.

![Figura 13]({{ '/assets/m1/m1_flota_30_dias.png' | relative_url }})

*Figura 13.* Vehículos y conductores en servicio requeridos por día durante los 30 días
pronosticados, por par de rutas. *Fuente:* elaboración propia.

![Figura 14]({{ '/assets/m1/m1_sensibilidad.png' | relative_url }})

*Figura 14.* Cambio en los vehículos-día al variar cada parámetro operativo ±10 %, y efecto de una
demanda real 10 % menor o mayor. *Fuente:* elaboración propia.

**2. Conductores.** Las horas de conducción por vehículo en un día son $$v \cdot 2\, t_{\text{viaje}}$$.
Los conductores en servicio por vehículo son $$\lceil \text{horas} / J_{\text{día}} \rceil$$. La
plantilla requerida es:

$$
\text{plantilla} = \left\lceil \frac{\overline{\text{conductores en servicio}}_{\text{semana pico}} \cdot 7}
{\min\!\big(\text{días de trabajo},\ J_{\text{semana}}/J_{\text{día}}\big)\,(1 - \text{ausentismo})} \right\rceil
$$

Con jornada diaria $$J_{\text{día}}$$ = 10 h, jornada semanal $$J_{\text{semana}}$$ = 42 h, 6
días de trabajo y 5 % de ausentismo, la plantilla es de **305 conductores**.
PENDIENTE **[VERIFICAR]**: citar desde la fuente oficial la normativa vigente sobre la jornada de
los conductores de transporte intermunicipal y la Ley 2101 de 2021 sobre la jornada semanal máxima.

**3. Valor del pronóstico.** Se dimensionó cada plan de 30 días del periodo de prueba con la media
o con el P90, y se comparó con la demanda real.

**Tabla 9.** Pasajeros sin atender y vehículos-día sobrantes por plan de 30 días (promedio de los
orígenes de prueba).

| Modelo | Dimensionar con | Pasajeros sin atender | % sin atender | Vehículos-día sobrantes | Vehículos-día faltantes | Costo (config) |
|---|---|---|---|---|---|---|
| Regresión lineal | media | 7.187 | 2,65 % | 305,7 | 226,1 | 10.243 |
| Regresión lineal | P90 | 2.100 | 0,77 % | 716,9 | 75,6 | **9.269** |
| MLP | media | 8.959 | 3,30 % | 258,0 | 268,2 | 11.539 |
| MLP | P90 | 3.440 | 1,27 % | 681,6 | 89,4 | 10.256 |

*Fuente:* elaboración propia. Costo = 1 × pasajero sin atender + 10 × vehículo-día sobrante
(costos relativos de `config.yaml`).

![Figura 15]({{ '/assets/m1/m1_valor_pronostico.png' | relative_url }})

*Figura 15.* Costo de cada opción según la razón entre el costo de un pasajero sin atender y el de
un vehículo-día sobrante. *Fuente:* elaboración propia.

- **Media o P90.** Dimensionar con el P90 reduce los pasajeros sin atender de 2,7–3,3 % a 0,8–1,3 %,
  a cambio de unos 400 vehículos-día sobrantes más por plan. Con costos asimétricos, el cuantil
  óptimo es $$c_{\text{falta}}/(c_{\text{falta}} + c_{\text{sobra}})$$ (problema del vendedor de
  periódicos). La Figura 15 muestra en qué razón de costos conviene cada opción.
- **¿Justifica la red su complejidad en términos operativos?** Con los costos del config, no. La
  regresión lineal con P90 es la opción más barata. Su banda es un poco más ancha (cobertura de
  0,92 frente a 0,90), así que deja menos pasajeros sin atender, y esa diferencia pesa más que el
  2 % de MAE que ganan las redes. Mejor precisión promedio no implica mejor decisión de flota.

**4. Temporada alta.** En el regreso de fin de año (1 a 15 de enero de 2026), el pronóstico del
MLP desde el 31 de diciembre requiere un máximo de 95 vehículos en un día, frente a 78,9 en un día
normal. Son **16 vehículos y 31 conductores adicionales**.

Los días de temporada alta son unos 78 al año (~21 %). Un vehículo comprado solo para el pico
quedaría ocioso la mayor parte del año. La recomendación es flota propia dimensionada para la
demanda base (P90 de una semana normal) y arriendo o convenios con otras empresas para el
excedente de la temporada, salvo que el costo anual de arrendar supere el costo de capital de un
vehículo propio. PENDIENTE: contrastar con costos reales de arriendo y de vehículo propio.

## 3.10 Limitaciones

- **Solo se registran los pasajeros que abordan en la terminal de origen**, no los que suben en la
  vía. La demanda real de la ruta es mayor que la observada.
- **Sentido de regreso.** Cada ruta tiene un regreso que es otra serie. Se incorpora en la flota
  porque cada vuelta cubre los dos sentidos y manda el más cargado. Para Medellín → Rionegro y
  Armenia → La Tebaida el regreso no aparece en los datos, y se supuso simétrico.
- **La demanda observada está limitada por la oferta.** Si no hay sillas, el pasajero no aparece
  (demanda censurada). En días de temporada alta, el pronóstico tiende a subestimar la demanda real.
- **Calidad del reporte.** 45 % de duplicados, todo 2024 sin datos y diciembre de 2025 incompleto.
  El modelo aprendió de 2021–2023 y 2025 y se evaluó en un periodo de prueba de cinco meses con una
  sola temporada alta completa.

## 3.11 Discusión y aprendizajes

PENDIENTE de redacción final. Puntos a desarrollar:

- **Calendario contra rezagos.** El calendario explica la mayor parte de la señal. Por eso un modelo
  lineal con buenas variables de calendario queda cerca de las redes.
- **Ventaja de las redes.** Las redes ganan un 4 % de MASE de forma consistente entre semillas, con
  hasta 43 veces más parámetros y entre 4 y 6 veces más tiempo de cómputo. Su P90 está mejor calibrado.
- **Del error a la decisión.** La métrica de error no basta para decidir: el valor operativo
  depende de la razón de costos y de la cobertura del cuantil.
- **Calidad de los datos.** Los problemas de los datos (duplicados, huecos, reporte parcial,
  códigos) tuvieron más efecto en el resultado que la elección de arquitectura.
- **Búsqueda de hiperparámetros.** SGD sin ajuste de la tasa de aprendizaje no converge en el
  presupuesto. Poisson y binomial negativa quedan parejas en validación.

# 4. Módulo 2: clasificación de conducción distractiva

PENDIENTE.

# 5. Módulo 3: recomendación de destinos de viaje

PENDIENTE.

# 6. Ética

PENDIENTE: manejo de datos, privacidad de conductores y usuarios, sesgos de los conjuntos y riesgos
de cada sistema. Para el Módulo 1: los datos son agregados por terminal y no contienen información
personal. El riesgo principal es dimensionar con datos incompletos y dejar pasajeros sin servicio en
zonas con terminales que reportan mal.

# 7. Uso de inteligencia artificial

PENDIENTE: principales prompts y su impacto en el resultado.

# 8. Cacería de la alucinación

PENDIENTE: al menos cinco hallazgos documentados con prompt, respuesta, sospecha, evidencia,
corrección y lección.

# Referencias

Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). *MSTL: A seasonal-trend decomposition
algorithm for time series with multiple seasonal patterns* (arXiv:2107.13462). arXiv.
https://doi.org/10.48550/arXiv.2107.13462

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of
Machine Learning Research, 13*, 281–305.

Cameron, A. C., & Trivedi, P. K. (2013). *Regression analysis of count data* (2.ª ed.). Cambridge
University Press.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y.
(2014). Learning phrase representations using RNN encoder–decoder for statistical machine
translation. En *Proceedings of the 2014 Conference on Empirical Methods in Natural Language
Processing* (pp. 1724–1734). https://doi.org/10.3115/v1/D14-1179

Congreso de la República de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso
remunerado de algunos días festivos*. PENDIENTE [VERIFICAR]: enlace oficial (SUIN-Juriscol).

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
Economic Statistics, 13*(3), 253–263.

Gardner, E. S., Jr., & McKenzie, E. (1985). Forecasting trends in time series. *Management
Science, 31*(10), 1237–1246.

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy.
*International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50.
https://doi.org/10.2307/1913643

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *International
Conference on Learning Representations*.

Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic
forecasting with autoregressive recurrent networks. *International Journal of Forecasting,
36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001

Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la
modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia.
https://www.datos.gov.co/resource/eh75-8ah6

Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. *Management
Science, 6*(3), 324–342.

Yu, K., & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters,
54*(4), 437–447.
