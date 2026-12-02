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
> (búsqueda de hiperparámetros y 30 semillas). El Módulo 2 está completo salvo la descripción del
> conjunto según sus autores. El Módulo 3 y las secciones comunes marcadas como PENDIENTE se completan
> después. La fundamentación común (sección 2) está redactada para los módulos 1 y 2.
> Los valores marcados **[VERIFICAR]** deben confirmarse con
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

Esta sección define los elementos que comparten las redes de los tres módulos. Las arquitecturas y
las pérdidas propias de cada problema están en la fundamentación de cada módulo (secciones 3.7, 4.7
y 5).

## 2.1 Neurona artificial y capa densa

Una neurona artificial (McCulloch y Pitts, 1943) recibe un vector $$x \in \mathbb{R}^d$$, calcula
una combinación lineal con pesos $$w$$ y sesgo $$b$$, y le aplica una función de activación no
lineal $$\varphi$$:

$$
a = \varphi\Big(\sum_{j=1}^{d} w_j x_j + b\Big) = \varphi(w^\top x + b).
$$

Una capa densa con $$m$$ neuronas apila $$m$$ de estas operaciones: $$a = \varphi(Wx + b)$$, con
$$W \in \mathbb{R}^{m\times d}$$. Un perceptrón multicapa encadena $$L$$ capas:

$$
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \varphi^{(l)}\big(z^{(l)}\big), \qquad
a^{(0)} = x,\quad l = 1,\dots,L .
$$

Sin la no linealidad $$\varphi$$, cualquier composición de capas sería una sola transformación
lineal. Las capas convolucionales (sección 4.7) y recurrentes (sección 3.7) son casos particulares
con pesos compartidos en el espacio o en el tiempo.

## 2.2 Funciones de activación

Funciones de activación usadas en los módulos ($$\Phi$$ y $$\phi$$ son la función de distribución y
la de densidad de la normal estándar):

- **ReLU** (Nair y Hinton, 2010): $$\max(0, z)$$, con derivada $$\mathbb{1}[z > 0]$$. Capas ocultas
  de las redes convolucionales (módulo 2) y de la cabeza de la red secuencial (módulo 1).
- **GELU** (Hendrycks y Gimpel, 2016): $$z\,\Phi(z)$$, con derivada $$\Phi(z) + z\,\phi(z)$$.
  Capa oculta del MLP final del módulo 1.
- **Sigmoide:** $$\sigma(z) = 1/(1+e^{-z})$$, con derivada $$\sigma(z)\,(1-\sigma(z))$$. Compuertas
  de la GRU (módulo 1).
- **Tangente hiperbólica:** $$\tanh z$$, con derivada $$1 - \tanh^2 z$$. Estado candidato de la GRU.
- **Exponencial:** $$e^{z}$$, su propia derivada. Salida de la media de conteos, que así es siempre
  positiva (módulo 1).
- **Softplus:** $$\log(1+e^{z})$$, con derivada $$\sigma(z)$$. Distancia entre la media y el P90, y
  dispersión de la binomial negativa (módulo 1).
- **Softmax:** $$p_k = e^{z_k} / \sum_j e^{z_j}$$, con derivada
  $$\partial p_k/\partial z_j = p_k(\mathbb{1}[k=j] - p_j)$$. Salida de las 5 clases (módulo 2).
- PENDIENTE: agregar las activaciones del módulo 3.

Las activaciones de salida no se eligen por desempeño sino por el **rango de la variable**:
- la exponencial garantiza una media de conteos positiva;
- softplus garantiza que el P90 no quede por debajo de la media;
- softmax produce probabilidades que suman 1.

ReLU y GELU se usan en las capas ocultas porque su derivada no se anula para entradas positivas, lo
que evita el desvanecimiento del gradiente que sufren la sigmoide y la tangente hiperbólica en sus
extremos.

## 2.3 Retropropagación del error

El entrenamiento minimiza una pérdida $$\mathcal{L}(\theta)$$ promediada sobre los ejemplos, donde
$$\theta$$ reúne todos los pesos y sesgos. La retropropagación (Rumelhart et al., 1986) calcula el
gradiente $$\nabla_\theta \mathcal{L}$$ aplicando la regla de la cadena desde la salida hacia la
entrada. Para el perceptrón multicapa de la sección 2.1 se define el error de la capa $$l$$ como
$$\delta^{(l)} = \partial \mathcal{L} / \partial z^{(l)}$$. Entonces:

$$
\delta^{(L)} = \nabla_{a^{(L)}}\mathcal{L} \odot \varphi^{(L)\prime}\big(z^{(L)}\big), \qquad
\delta^{(l)} = \Big(W^{(l+1)\top} \delta^{(l+1)}\Big) \odot \varphi^{(l)\prime}\big(z^{(l)}\big),
$$

$$
\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)}\, a^{(l-1)\top}, \qquad
\frac{\partial \mathcal{L}}{\partial b^{(l)}} = \delta^{(l)} .
$$

Un paso hacia adelante guarda las $$z^{(l)}$$ y $$a^{(l)}$$, y un paso hacia atrás calcula todos
los gradientes con un costo del mismo orden que el paso hacia adelante. En las redes recurrentes la
misma recursión se aplica a lo largo del tiempo (retropropagación a través del tiempo). En las
convolucionales, los gradientes de los pesos compartidos se suman sobre todas las posiciones. En la
práctica, PyTorch calcula estos gradientes con diferenciación automática (Goodfellow et al., 2016).

Con softmax y entropía cruzada, el error de salida se simplifica a $$\delta^{(L)} = p - y$$
(sección 4.7). Con la pérdida de Poisson y la salida $$\mu = s\,e^{o}$$ queda
$$\partial \ell / \partial o = \mu - y$$. En los dos casos, el error es la predicción menos lo
observado.

## 2.4 Optimizadores

Los gradientes se estiman en minilotes $$\mathcal{B}$$ (256 ejemplos en el módulo 1 y 64 imágenes
en el módulo 2): $$g_t = \nabla_\theta \frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}} \ell_i(\theta_{t-1})$$.

**SGD con momento de Nesterov** (Sutskever et al., 2013), con momento $$\beta = 0{,}9$$ y tasa de
aprendizaje $$\eta$$:

$$
v_t = \beta\, v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta\,\big(g_t + \beta\, v_t\big).
$$

**AdamW** (Loshchilov y Hutter, 2019), la versión de Adam (Kingma y Ba, 2015) con decaimiento de
pesos desacoplado. Con $$\beta_1 = 0{,}9$$, $$\beta_2 = 0{,}999$$ y $$\epsilon = 10^{-8}$$:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\, g_t, &
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\, g_t^2, \\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, &
\hat v_t &= \frac{v_t}{1-\beta_2^t}, \\
\theta_t &= \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1}\right). & &
\end{aligned}
$$

Cada parámetro tiene su propia escala de paso, $$1/\sqrt{\hat v_t}$$: los parámetros con gradientes
grandes o ruidosos avanzan más despacio. La corrección $$1-\beta^t$$ compensa que $$m_0 = v_0 = 0$$.

**Tasa de aprendizaje.** En el módulo 2 la tasa decae con un coseno (Loshchilov y Hutter, 2017), de
$$\eta_0$$ a 0 en $$T$$ épocas: $$\eta_t = \tfrac{1}{2}\eta_0\,(1 + \cos(\pi t / T))$$. En el
módulo 1 la tasa es constante, y la norma del gradiente se recorta a 1 antes de cada paso para
evitar saltos grandes en las redes recurrentes.

En las búsquedas de los dos módulos, AdamW superó a SGD (secciones 3.7 y 4.6). En el módulo 1,
ninguna configuración con SGD convergió en el presupuesto de épocas.

## 2.5 Regularización

**Decaimiento de pesos.** Penaliza pesos grandes. En SGD equivale a sumar
$$\tfrac{\lambda}{2}\lVert\theta\rVert^2$$ a la pérdida (regularización L2). En Adam no equivale:
el término de L2 entraría dividido por $$\sqrt{\hat v_t}$$ y los parámetros con gradientes grandes
se regularizarían menos. AdamW aplica $$\lambda\,\theta$$ directamente en la actualización (sección
2.4) para que todos los pesos decaigan al mismo ritmo (Loshchilov y Hutter, 2019). La búsqueda
eligió $$\lambda \in \{0;\ 10^{-4};\ 10^{-3}\}$$.

**Dropout** (Srivastava et al., 2014). En entrenamiento, cada activación se anula con probabilidad
$$p$$ y las que quedan se escalan para conservar el valor esperado:

$$
\tilde a = \frac{r \odot a}{1-p}, \qquad r_j \sim \text{Bernoulli}(1-p).
$$

En inferencia no se anula nada. Impide que las neuronas dependan de otras neuronas concretas, y
equivale aproximadamente a promediar muchas subredes. Se usó entre las capas densas, en la cabeza
de las redes convolucionales y entre las capas recurrentes ($$p$$ entre 0 y 0,4, según la búsqueda).

**Parada temprana** (Prechelt, 1998). Después de cada época se evalúa el criterio en validación: la
pérdida en el módulo 1 y el F1 macro en el módulo 2. Se guardan los pesos de la mejor época, y el
entrenamiento se detiene si el criterio no mejora en una paciencia de 15 épocas (módulo 1) o 5
(módulo 2). Al final se restauran los mejores pesos. Limita el número efectivo de pasos de
optimización, y con él la capacidad de memorizar. Las curvas de aprendizaje (Figuras 8, 9, 27 y 28)
marcan la época elegida.

**Regularizaciones propias de cada módulo:**
- **Aumento de datos y suavizado de etiquetas** en el módulo 2 (secciones 4.6 y 4.7).
- **Restricciones de la arquitectura** en el módulo 1: un modelo global con *embedding* de ruta
  comparte los pesos entre rutas, y la cabeza garantiza que el P90 no quede por debajo de la media.
- **Normalización por lotes** en el módulo 2 (sección 4.7): estabiliza el entrenamiento y, por el
  ruido de las estadísticas de cada lote, también regulariza un poco.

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

> Estado de esta sección: todos los resultados son de las corridas reales. PENDIENTE: la
> construcción del conjunto según el artículo de los autores y la referencia completa.

## 4.1 Caso de uso

La empresa instala una cámara en la cabina de cada vehículo, orientada al conductor. Un modelo que
corre en un equipo de cómputo a bordo clasifica cada cuadro y, cuando la probabilidad de una
conducta distractora supera un umbral, genera una **alerta sonora inmediata al conductor**. El
mismo evento se registra (cuadro, hora, ruta y vehículo) para el **coordinador de seguridad vial**
de la empresa, que lo revisa al final del turno y decide acciones de formación o seguimiento.

**Restricciones del vehículo:**
- **Cámara:** de cabina, con iluminación variable (día, noche, contraluz).
- **Cómputo:** limitado, sin GPU dedicada. Por eso interesan redes livianas y una resolución de
  entrada moderada (224 × 224).
- **Latencia:** del orden de un segundo entre el cuadro y la alerta, para que el conductor la
  asocie con lo que estaba haciendo.

Una alerta que no se dispara deja pasar un riesgo; una que se dispara sin motivo hace que los
conductores dejen de prestarle atención. Por eso el umbral se elige con costos (sección 4.10).

## 4.2 Datos

Se usó el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), publicado en Mendeley
Data y descrito en *Data in Brief* (PENDIENTE: completar la referencia del artículo). Contiene
imágenes de conductores de carros particulares y buses públicos tomadas con celulares en Dhaka
(Bangladés), en cinco clases: conducción segura (`safe_driving`), giro (`turning`), escribir en el
teléfono (`texting_phone`), hablar por teléfono (`talking_phone`) y otros comportamientos riesgosos
(`other_activities`: beber, voltear hacia atrás, somnolencia).

PENDIENTE: a partir del artículo de los autores, explicar cómo se construyó el conjunto, incluido
el aumento de datos aplicado antes de la publicación.

De los 7.286 archivos, **10 están dañados desde la fuente**: 6 de `other_activities` y 4 de
`turning`. Tienen entre 40 y 51 KB, pero su contenido empieza con ceros y no se pueden decodificar
como imagen. Se excluyen y se listan en `outputs/imagenes_invalidas.csv`. Quedan **7.276 imágenes**.

**Tabla 10.** Imágenes por clase y por partición.

| Clase | Imágenes | % | Entrenamiento | Validación | Prueba |
|---|---|---|---|---|---|
| `safe_driving` | 1.679 | 23,1 | 1.116 | 287 | 276 |
| `texting_phone` | 1.561 | 21,5 | 1.128 | 207 | 226 |
| `talking_phone` | 1.513 | 20,8 | 985 | 250 | 278 |
| `turning` | 1.339 | 18,4 | 972 | 224 | 143 |
| `other_activities` | 1.184 | 16,3 | 820 | 182 | 182 |
| **Total** | **7.276** | 100 | **5.021** (69,0 %) | **1.150** (15,8 %) | **1.105** (15,2 %) |

*Fuente:* elaboración propia con datos de Afridi et al. (2024) (`inventario_resumen.json`, `splits/verificacion.json`).

**Tabla 11.** Resoluciones y fuentes de las imágenes.

| Fuente (patrón del nombre) | Imágenes | Resoluciones |
|---|---|---|
| `img_640x480`: cuadros de sesiones de grabación (`img_#.jpg`) | 6.629 | 640 × 480 |
| `png_fecha`: PNG con fecha y hora en el nombre | 183 | 683 × 384 (canal alfa: RGBA) |
| `celular`: fotos de celular (`IMG_..._HDR_AE.jpg`, etc.) | 464 | de 720 × 1280 a 4096 × 3072, en ambas orientaciones |

*Fuente:* elaboración propia (`inventario_resumen.json`). 200 imágenes vienen en RGBA y se
convierten a RGB.

![Figura 16]({{ '/assets/m2/m2_imgs_por_clase.png' | relative_url }})

*Figura 16.* Número de imágenes por clase. *Fuente:* elaboración propia con datos de Afridi et al. (2024).

![Figura 17]({{ '/assets/m2/m2_ejemplos_por_clase.png' | relative_url }})

*Figura 17.* Ejemplos representativos de cada clase. *Fuente:* Afridi et al. (2024).

## 4.3 Análisis descriptivo

**Balance de clases.** El conjunto está moderadamente balanceado (Tabla 10): la clase más grande
(`safe_driving`, 1.679) tiene 1,4 veces las imágenes de la más pequeña (`other_activities`, 1.184).
No se usaron pesos por clase. El F1 macro, que pesa igual a todas las clases, es la métrica principal.

**Iluminación.** El brillo medio es parecido en todas las clases: de 0,360 (`texting_phone`) a
0,388 (`other_activities`), en una escala de 0 a 1 (Figura 18). La iluminación varía entre
imágenes, pero no distingue las clases, así que el modelo no puede usarla como atajo.

![Figura 18]({{ '/assets/m2/m2_brillo_por_clase.png' | relative_url }})

*Figura 18.* Distribución del brillo medio de las imágenes por clase. *Fuente:* elaboración propia.

**Ángulo, fuente y tipo de vehículo.** El 91 % de las imágenes son cuadros de 640 × 480 de sesiones
de grabación; el 9 % restante son fotos de celular y PNG con otras resoluciones y encuadres
(Tabla 11).

**Imágenes casi idénticas.** Es el rasgo más importante del conjunto:
- **5.076 imágenes (69,8 %)** tienen al menos un duplicado estricto, agrupadas en **586 grupos de
  duplicados**.
- **68 duplicados estrictos tienen etiquetas distintas**: la misma imagen, o casi la misma, aparece
  en dos clases. Es ruido de etiquetado: ningún modelo puede acertar las dos
  (`splits/duplicados_etiquetas_distintas.csv`).
- Los cuadros consecutivos de una sesión muestran al mismo conductor, el mismo vehículo y el mismo
  fondo, a menudo en varias clases (Figura 19).

![Figura 19]({{ '/assets/m2/m2_ejemplos_duplicados.png' | relative_url }})

*Figura 19.* Pares de imágenes duplicadas o casi idénticas detectadas. *Fuente:* elaboración propia.

**Hipótesis sobre las clases difíciles de separar:**
1. **`talking_phone` frente a `texting_phone`.** En las dos hay un teléfono en la mano; cambia la
   posición (junto a la oreja o frente al pecho), que se distingue en pocos píxeles.
2. **`safe_driving` frente a `turning`.** Las dos tienen las manos en el volante; el giro solo se ve
   en la rotación del volante y de la cabeza.
3. **`other_activities` es la más difícil.** Mezcla conductas muy distintas (beber, voltear,
   somnolencia) y se confundirá con varias clases.

La sección 4.8 contrasta estas hipótesis con la matriz de confusión.

## 4.4 Partición sin fuga de información

Una partición aleatoria por imagen pondría cuadros casi idénticos de la misma sesión en
entrenamiento y en prueba: la red memorizaría al conductor y al fondo, y la métrica quedaría
inflada. La partición se hizo por **grupos**, en tres pasos (`particion.py`):

1. **Duplicados estrictos.** Se calcula un hash perceptual (pHash de 64 bits; Zauner, 2010) de cada
   imagen y de su versión espejada. Dos imágenes son duplicadas si la distancia de Hamming entre
   sus hashes es como máximo 2, o si la similitud coseno de sus vectores de características
   (ResNet-18 preentrenada) es al menos 0,985. Con umbrales más laxos (Hamming 6, coseno 0,95) los
   grupos se encadenaban en 3 componentes gigantes y la prueba quedaba con una sola imagen.
2. **Grupos por sesión.** El conjunto no trae un identificador de conductor, así que las sesiones
   se aproximan agrupando los vectores de características con el método de Ward (Ward, 1963).
   Quedan **150 grupos**, con una mediana de 32,5 imágenes y un máximo de 258. Los duplicados
   estrictos se fuerzan a caer en el mismo grupo. 105 de los 150 grupos tienen imágenes de varias
   clases: son sesiones en las que el mismo conductor hace varias conductas.
3. **Reparto de grupos.** Grupos completos van a entrenamiento (70 %), validación (15 %) o prueba
   (15 %). De 200 repartos aleatorios se eligió el más balanceado por clase y por fuente (el
   intento 6, con un desbalance de 0,110).

**Verificación.** Para cada imagen de validación (1.150) y de prueba (1.105) se buscó su vecino
más cercano en entrenamiento (`splits/verificacion.json`, Figura 21). La menor distancia de Hamming
fue 4 en ambas particiones, y el umbral de duplicado es 2. La mayor similitud coseno fue 0,983, y
el umbral es 0,985. Ninguna imagen de validación o prueba tiene un duplicado estricto en
entrenamiento.

Ningún grupo tiene imágenes en dos particiones. Las tres fuentes quedan en todas las particiones:
la prueba tiene 1.021 cuadros de sesiones, 51 fotos de celular y 33 PNG. El coseno máximo (0,983)
queda cerca del umbral (0,985). Quedan pares parecidos entre particiones, pero de sesiones que la
agrupación separó.

**Costo de la fuga** (`fuga.py`). Se entrenó la misma red (ajuste fino) con las dos particiones,
con 3 semillas cada una.

**Tabla 12.** Efecto de la partición en la métrica.

| Partición | Imágenes de prueba con su sesión en entrenamiento | Con un duplicado estricto en entrenamiento | F1 macro validación | F1 macro prueba | Exactitud prueba |
|---|---|---|---|---|---|
| Por sesiones (la usada) | 0 % | 0 % | 0,880 ± 0,009 | 0,886 ± 0,008 | 0,891 ± 0,010 |
| Aleatoria por imagen | 100 % | 63,8 % | 0,962 ± 0,002 | 0,956 ± 0,003 | 0,958 ± 0,003 |

*Fuente:* elaboración propia (salida de `fuga.py`; media ± desviación de 3 semillas).

Con una partición aleatoria, todas las imágenes de prueba tienen su sesión en entrenamiento, y
casi dos de cada tres tienen un duplicado estricto allí. El F1 macro sube **0,069** (de 0,886 a
0,956): ese aumento no es capacidad de generalizar, es memoria de la sesión.

![Figura 20]({{ '/assets/m2/m2_distribucion_particiones.png' | relative_url }})

*Figura 20.* Distribución de imágenes por clase y por partición. *Fuente:* elaboración propia.

![Figura 21]({{ '/assets/m2/m2_verificacion_fuga.png' | relative_url }})

*Figura 21.* Distancia de cada imagen de validación y prueba a su vecino más cercano en
entrenamiento, frente a los umbrales de duplicado. *Fuente:* elaboración propia.

![Figura 22]({{ '/assets/m2/m2_ejemplos_grupos.png' | relative_url }})

*Figura 22.* Ejemplos de grupos por sesión (cada fila es un grupo). *Fuente:* elaboración propia.

## 4.5 Modelo de referencia

Regresión logística multinomial sobre las 512 características de la penúltima capa de una
ResNet-18 preentrenada en ImageNet (He et al., 2016; Deng et al., 2009) y **congelada**. Usa la
misma partición y el mismo preprocesamiento que las redes. La regularización se eligió entre 8
valores de $$C$$, de $$10^{-4}$$ a 10, por el F1 macro de validación: $$C = 0{,}001$$, con
2.565 parámetros entrenables (512 × 5 pesos + 5 sesgos).

## 4.6 Redes neuronales

**(a) Red convolucional desde cero.** Cuatro bloques convolucionales; la búsqueda eligió 64, 128,
256 y 512 canales. Cada bloque tiene convolución 3 × 3, normalización por lotes (Ioffe y Szegedy,
2015), ReLU y *max pooling*. Les siguen un *pooling* promedio global, dropout y una capa lineal de
5 salidas.

**(b) Red preentrenada con ajuste fino.** Se probaron ResNet-18, EfficientNet-B0 (Tan y Le, 2019)
y MobileNetV3-Large (Howard et al., 2019), preentrenadas en ImageNet, con una cabeza nueva (dropout
y capa lineal de 5 salidas). Las primeras épocas solo se entrena la cabeza con el cuerpo congelado.
Después se descongela todo y el cuerpo aprende con una tasa de aprendizaje menor que la cabeza.

**Entrenamiento:**
- entrada de 224 × 224 (imágenes preprocesadas a 256 × 256);
- AdamW (Loshchilov y Hutter, 2019) o SGD con momentum;
- tasa de aprendizaje con decaimiento coseno (Loshchilov y Hutter, 2017);
- suavizado de etiquetas opcional (Szegedy et al., 2016);
- parada temprana sobre el F1 macro de validación, con paciencia de 5 épocas.

**Aumento de datos (solo en entrenamiento):** recorte aleatorio con escala entre 0,8 y 1,0,
rotación y variación de brillo, contraste y saturación (la intensidad de las dos últimas la elige
la búsqueda). **No** se usa el volteo horizontal: espejar la imagen pasa el volante de la derecha
(Bangladés) a la izquierda, como en Colombia, y eso cambia la distribución de las imágenes. Queda
como experimento documentado.

**Búsqueda de hiperparámetros.** Búsqueda aleatoria (Bergstra y Bengio, 2012) de 20
configuraciones por familia, de 12 épocas cada una, eligiendo por el F1 macro de validación.

![Figura 23]({{ '/assets/m2/m2_busqueda_scratch.png' | relative_url }})

*Figura 23.* F1 macro de validación de las 20 configuraciones de la red desde cero. *Fuente:* elaboración propia.

![Figura 24]({{ '/assets/m2/m2_busqueda_finetune.png' | relative_url }})

*Figura 24.* F1 macro de validación de las 20 configuraciones del ajuste fino. *Fuente:* elaboración propia.

**Configuraciones elegidas:**
- **Red desde cero** (F1 de validación 0,798; 4.689.861 parámetros; búsqueda de 4.169 s): canales
  64-128-256-512, dropout 0,1, suavizado de etiquetas 0,1, AdamW con tasa de aprendizaje 0,001 sin
  decaimiento de pesos, rotación de 10° y sin variación de color.
- **Ajuste fino** (F1 de validación 0,882; 11.179.077 parámetros; búsqueda de 1.908 s): ResNet-18,
  tasa de aprendizaje 0,001 para la cabeza y 0,0001 para el cuerpo (factor 0,1), dropout 0,2,
  decaimiento de pesos 0,0001, rotación de 20° y variación de color de 0,2.

Ganó ResNet-18, la red base más simple de las tres. El suavizado de etiquetas ayudó a la red desde
cero, lo que es coherente con el ruido de etiquetado de la sección 4.3.

![Figura 25]({{ '/assets/m2/m2_arquitectura_scratch.png' | relative_url }})

*Figura 25.* Arquitectura de la red desde cero: capas, dimensiones, activaciones y parámetros
entrenables. *Fuente:* elaboración propia.

![Figura 26]({{ '/assets/m2/m2_arquitectura_finetune_resnet18.png' | relative_url }})

*Figura 26.* Arquitectura de la red con ajuste fino (ResNet-18 y cabeza nueva). *Fuente:* elaboración propia.

![Figura 27]({{ '/assets/m2/m2_scratch_curvas.png' | relative_url }})

*Figura 27.* Curvas de aprendizaje de la red desde cero, con la época de parada temprana.
*Fuente:* elaboración propia.

![Figura 28]({{ '/assets/m2/m2_finetune_curvas.png' | relative_url }})

*Figura 28.* Curvas de aprendizaje de la red con ajuste fino. *Fuente:* elaboración propia.

## 4.7 Fundamentación matemática del módulo

**Convolución.** Para una entrada $$X$$ con $$C$$ canales y un filtro $$K$$ de tamaño $$k\times k$$:

$$
(X * K)_{i,j} = \sum_{c=1}^{C}\sum_{m=0}^{k-1}\sum_{n=0}^{k-1} X_{c,\,i+m,\,j+n}\,K_{c,m,n} + b .
$$

Cada canal de salida usa su propio filtro. Los pesos se comparten en toda la imagen, lo que da
equivariancia a traslaciones con muchos menos parámetros que una capa densa.

**Pooling.** El *max pooling* toma $$\max_{(m,n)\in\mathcal{R}_{ij}} X_{m,n}$$ en cada región
$$\mathcal{R}_{ij}$$. El *pooling* promedio global toma la media de cada canal.

**Normalización por lotes** (Ioffe y Szegedy, 2015). Para cada canal, con la media
$$\mu_\mathcal{B}$$ y la varianza $$\sigma^2_\mathcal{B}$$ del lote:

$$
\hat x = \frac{x - \mu_\mathcal{B}}{\sqrt{\sigma^2_\mathcal{B} + \epsilon}}, \qquad y = \gamma\,\hat x + \beta .
$$

En inferencia se usan las medias móviles acumuladas en entrenamiento.

**Softmax y entropía cruzada.** Con *logits* $$z \in \mathbb{R}^K$$:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} .
$$

Si la clase observada sigue una distribución categórica (multinomial con un ensayo) de parámetros
$$p$$, la verosimilitud de $$N$$ imágenes independientes es $$\prod_{i}\prod_k p_{ik}^{y_{ik}}$$.
Su logaritmo negativo, promediado, es la entropía cruzada:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} y_{ik}\log p_{ik},
\qquad \frac{\partial \mathcal{L}_i}{\partial z_{ik}} = p_{ik} - y_{ik}.
$$

Con suavizado de etiquetas, $$y$$ se reemplaza por $$(1-\varepsilon)\,y + \varepsilon/K$$
($$\varepsilon = 0{,}1$$ en la red desde cero).

**Ajuste fino.** Con parámetros $$\theta = (\theta_{\text{cuerpo}}, \theta_{\text{cabeza}})$$
iniciados en los pesos de ImageNet (la cabeza, al azar), se minimiza $$\mathcal{L}$$:
- durante las primeras $$E_f$$ épocas solo respecto a $$\theta_{\text{cabeza}}$$;
- después respecto a todo $$\theta$$, con tasas $$\eta$$ para la cabeza y $$m\,\eta$$ para el
  cuerpo ($$m = 0{,}1$$), para no destruir las características aprendidas.

**Aumento de datos.** Cada imagen de entrenamiento se transforma al azar en cada época:
- recorte aleatorio de un área entre el 80 % y el 100 % de la imagen, reescalado a 224 × 224;
- rotación de un ángulo uniforme en $$[-r, r]$$ ($$r$$ = 20° en el ajuste fino, 10° desde cero);
- brillo, contraste y saturación multiplicados por un factor uniforme en $$[1-j,\ 1+j]$$
  ($$j$$ = 0,2 en el ajuste fino; sin variación de color desde cero).

**Métricas.** Con $$TP_k$$, $$FP_k$$ y $$FN_k$$ de la clase $$k$$ en el conjunto de prueba:

$$
\text{precisión}_k = \frac{TP_k}{TP_k + FP_k},\quad
\text{sensibilidad}_k = \frac{TP_k}{TP_k + FN_k},\quad
F1_k = \frac{2\,\text{precisión}_k\,\text{sensibilidad}_k}{\text{precisión}_k + \text{sensibilidad}_k},
$$

$$
\text{F1 macro} = \frac{1}{K}\sum_k F1_k, \qquad \text{exactitud} = \frac{\sum_k TP_k}{N}.
$$

**Grad-CAM** (Selvaraju et al., 2017). Para la clase $$c$$ y los mapas de activación $$A^k$$ de la
última capa convolucional:

$$
\alpha_k^c = \frac{1}{Z}\sum_{i}\sum_{j}\frac{\partial y^c}{\partial A^k_{ij}}, \qquad
L^c_{\text{Grad-CAM}} = \text{ReLU}\Big(\sum_k \alpha_k^c A^k\Big).
$$

El mapa se reescala al tamaño de la imagen y se superpone. Muestra qué regiones aumentan la
puntuación de la clase.

## 4.8 Evaluación

**Tabla 13.** Comparación en prueba (1.105 imágenes). Para las redes: media ± desviación estándar
en 30 semillas; la referencia es determinista.

| Modelo | Exactitud | F1 macro | F1 validación | Parámetros entrenables | Configuraciones | Tiempo total (s) |
|---|---|---|---|---|---|---|
| Regresión logística (ResNet-18 congelada) | 0,692 | 0,678 | 0,527 | 2.565 | 8 | 1,3* |
| Red desde cero | 0,732 ± 0,045 | 0,706 ± 0,048 | 0,798 | 4.689.861 | 20 | 12.642 |
| Ajuste fino (ResNet-18) | **0,889 ± 0,011** | **0,884 ± 0,013** | **0,882** | 11.179.077 | 20 | 5.281 |

*Fuente:* elaboración propia (`runs/baseline_resnet18/metricas.json`, `runs/seeds_*/resumen.json`,
`search/*/resumen.json`). El tiempo total suma la búsqueda y las 30 semillas en GPU. \*Solo el
ajuste de la regresión, con las características ya extraídas.

**Tabla 14.** Variabilidad en 30 semillas (prueba).

| Red | F1 macro: media | Desviación | Mínimo | Máximo | Exactitud: media | Mejor época (media) | Segundos por corrida |
|---|---|---|---|---|---|---|---|
| Red desde cero | 0,706 | 0,048 | 0,565 | 0,779 | 0,732 | 11,1 | 282 |
| Ajuste fino | 0,884 | 0,013 | 0,847 | 0,901 | 0,889 | 9,1 | 112 |

*Fuente:* elaboración propia (`runs/seeds_*/resumen.json`).

![Figura 29]({{ '/assets/m2/m2_comparacion_semillas.png' | relative_url }})

*Figura 29.* F1 macro de prueba de las redes en 30 semillas (cajas) frente a la regresión
logística determinista (línea). *Fuente:* elaboración propia (`comparar.py`).

**Lectura de los resultados.**
- **El ajuste fino domina** (Figura 29). Su F1 macro (0,884) supera en **0,21** a la regresión logística sobre
  características congeladas y en **0,18** a la red desde cero. Incluso su peor semilla (0,847)
  supera a la mejor semilla de la red desde cero (0,779).
- **Por qué no basta con congelar la red.** Las características genéricas de ImageNet, sin
  adaptar, no separan bien estas conductas: la regresión logística llega a 0,678. Hay que ajustar
  la red a la postura del conductor y a la posición del teléfono.
- **Inestabilidad de la red desde cero.** Su desviación entre semillas (0,048) es casi 4 veces la
  del ajuste fino, y su peor semilla cae a 0,565. Con unas 5.000 imágenes de entrenamiento agrupadas
  en 150 sesiones, aprender todo desde cero depende mucho de la inicialización.
- **Costo.** El ajuste fino tiene más parámetros, pero converge antes: 112 s por corrida frente a
  282 s, y menos de la mitad del tiempo total.
- **Validación y prueba de la referencia.** La regresión logística tiene F1 de 0,527 en validación
  y 0,678 en prueba. Esa diferencia sugiere que las sesiones de validación son más difíciles para
  características congeladas. No afecta la comparación: todos los modelos se evalúan en la misma
  prueba.

**Tabla 15.** Precisión, sensibilidad y F1 por clase en prueba: regresión logística y ajuste fino
(modelo final guardado, F1 macro 0,898).

| Clase | Imágenes | Referencia: precisión | Referencia: sensibilidad | Referencia: F1 | Ajuste fino: precisión | Ajuste fino: sensibilidad | Ajuste fino: F1 |
|---|---|---|---|---|---|---|---|
| `safe_driving` | 276 | 0,749 | 0,757 | 0,753 | 0,872 | 0,935 | 0,902 |
| `talking_phone` | 278 | 0,860 | 0,662 | 0,748 | 0,965 | 0,892 | 0,927 |
| `texting_phone` | 226 | 0,674 | 0,788 | 0,727 | 0,960 | 0,947 | 0,953 |
| `turning` | 143 | 0,635 | 0,790 | 0,704 | 0,956 | 0,909 | 0,932 |
| `other_activities` | 182 | 0,476 | 0,445 | 0,460 | 0,751 | 0,797 | 0,773 |

*Fuente:* elaboración propia (`runs/baseline_resnet18/metricas.json`, `runs/finetune/reporte_clases.csv`).

**Contraste de las hipótesis.** Con la matriz de confusión de la referencia:
1. **`other_activities` es la clase más difícil: se confirma.** Tiene un F1 de 0,46. Sus errores se
   reparten entre `turning` (41 de 182), `safe_driving` (30) y `texting_phone` (20).
2. **Confusión entre `talking_phone` y `texting_phone`: se confirma, pero en un solo sentido.** 46 de
   las 278 imágenes de hablar se clasifican como escribir, y solo 11 de las 226 de escribir como hablar.
3. **Confusión entre `safe_driving` y `turning`: menor de lo esperado.** Hay 12 y 11 errores en cada
   sentido. La confusión principal de `safe_driving` es con `other_activities` (35).

Con el ajuste fino (Tabla 15 y Figura 30), las tres hipótesis se mantienen en el mismo orden, con
errores mucho menores:
- **`other_activities` sigue siendo la clase más difícil** (F1 de 0,773 frente a más de 0,90 en
  las demás). Es una clase heterogénea, y sus errores van sobre todo hacia otras clases.
- **El problema de `talking_phone` sigue siendo de sensibilidad** (0,892), mientras que su
  precisión es alta (0,965): el modelo pierde llamadas, pero casi nunca las inventa.
- **`safe_driving` tiene la precisión más baja después de `other_activities`** (0,872) y una
  sensibilidad alta (0,935). Algunas conductas se clasifican como conducción segura. Para el
  negocio es el error más costoso, porque son distracciones que no generan alerta.

La matriz de confusión (Figura 30) confirma de dónde vienen esos falsos `safe_driving`: de
`other_activities` y de `talking_phone`. Son justo las dos clases con menor sensibilidad, así que
ese patrón explica buena parte de las distracciones que no generarían alerta.

![Figura 30]({{ '/assets/m2/m2_finetune_matriz_confusion.png' | relative_url }})

*Figura 30.* Matriz de confusión del mejor modelo (ajuste fino) en el conjunto de prueba.
*Fuente:* elaboración propia.

![Figura 31]({{ '/assets/m2/m2_finetune_aciertos.png' | relative_url }})

*Figura 31.* Diez imágenes de prueba bien clasificadas, con su clase real y la probabilidad
asignada. *Fuente:* elaboración propia con imágenes de Afridi et al. (2024).

![Figura 32]({{ '/assets/m2/m2_finetune_errores.png' | relative_url }})

*Figura 32.* Diez imágenes de prueba mal clasificadas. *Fuente:* elaboración propia con imágenes de
Afridi et al. (2024).

Muchos errores de la Figura 32 son imágenes tomadas desde un ángulo en el que no se ven las manos
ni el teléfono: el brazo, el volante o el propio cuerpo del conductor los tapan. Sin esa evidencia
visual, una llamada o una actividad se parece a conducir normalmente, y el modelo elige
`safe_driving`. Coincide con las confusiones de la matriz: `talking_phone` y `other_activities`
hacia `safe_driving`. Es un límite de la información en la imagen, más que del modelo. Una segunda
cámara o una cámara ubicada para ver siempre las manos reduciría este error. Una parte menor puede
deberse al ruido de etiquetado (68 duplicados con etiquetas distintas, sección 4.3).

![Figura 33]({{ '/assets/m2/m2_finetune_por_fuente.png' | relative_url }})

*Figura 33.* F1 macro por fuente de imagen (cuadros de 640 × 480, PNG con fecha, fotos de
celular). *Fuente:* elaboración propia.

## 4.9 Interpretabilidad

Se usó Grad-CAM (Selvaraju et al., 2017) sobre la última capa convolucional del mejor modelo, en
aciertos y en errores. La pregunta es si el modelo mira al conductor y al teléfono o al fondo del
vehículo.

![Figura 34]({{ '/assets/m2/m2_finetune_gradcam.png' | relative_url }})

*Figura 34.* Mapas Grad-CAM sobre aciertos y errores del mejor modelo. *Fuente:* elaboración propia.

Los mapas se concentran principalmente en **la cara y las manos del conductor**: las regiones que
distinguen las conductas (teléfono en la oreja o frente al pecho, manos fuera del volante,
dirección de la cabeza). El modelo no se apoya sobre todo en el fondo ni en el vehículo, así que
lo aprendido es en buena medida la conducta y no solo el escenario de la sesión. Aun así, el
experimento de fuga (Tabla 12) muestra que el escenario ayuda cuando está disponible.

En los errores, el mapa sigue buscando la cara y las manos, pero en esas imágenes las manos o el
teléfono no se ven por el ángulo de la cámara. Grad-CAM confirma la explicación de los errores: el
modelo mira donde debe, pero la evidencia no está en la imagen.

## 4.10 Preguntas de negocio

**1. Política de alertas.** Las clases se agrupan así:
- **Sin alerta:** `safe_driving` y `turning`. El giro es una maniobra normal de conducción y
  alertarlo generaría falsas alarmas constantes.
- **Con alerta:** `texting_phone`, `talking_phone` y `other_activities`.

La probabilidad de alerta es la suma de las probabilidades de las clases con alerta, y la alerta se
dispara si supera el umbral $$u$$. Para traducir los errores a una operación real:
- **Prevalencia supuesta:** en la conducción real, la mayoría de los cuadros son de conducción
  normal. Las tasas por cada 1.000 imágenes se recalculan con una prevalencia supuesta de
  distracción del 5 %, en lugar de la proporción del conjunto de prueba.
- **Fórmulas:** falsas alarmas = $$(1-0{,}05)(1-\text{especificidad})\cdot 1000$$; distracciones
  no detectadas = $$0{,}05\,(1-\text{sensibilidad})\cdot 1000$$.
- **Costos:** 1 por falsa alarma y 20 por distracción no detectada (`config.yaml`, sección `alert`):
  dejar pasar una distracción se considera 20 veces peor que una falsa alarma.
- **Elección:** el umbral se elige en **validación**, minimizando el costo esperado, y se reporta en prueba.

**Tabla 16.** Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes, según el umbral
(ajuste fino, prueba, prevalencia de distracción del 5 %).

| Umbral | Sensibilidad | Especificidad | Falsas alarmas | No detectadas | Costo |
|---|---|---|---|---|---|
| 0,30 | 0,968 | 0,876 | 117,9 | 1,6 | 150,0 |
| 0,50 | 0,943 | 0,921 | 74,8 | 2,8 | 131,7 |
| **0,55** (mínimo costo en prueba) | 0,939 | 0,936 | 61,2 | 3,1 | **122,4** |
| 0,70 | 0,888 | 0,962 | 36,3 | 5,6 | 148,5 |
| **0,80** (elegido en validación) | 0,854 | 0,974 | 24,9 | 7,3 | 170,7 |
| 0,90 | 0,774 | 0,983 | 15,9 | 11,3 | 241,8 |

*Fuente:* elaboración propia (`runs/finetune/alertas.csv`, `umbral_alerta.json`). Costo = 1 × falsa
alarma + 20 × distracción no detectada.

Con el umbral elegido en validación (0,8), por cada 1.000 cuadros hay unas **25 falsas alarmas** y
**7 distracciones no detectadas**: el modelo detecta el 85 % de las distracciones. En prueba, el
umbral de menor costo es 0,55: con él se detecta el 94 %, a cambio de 61 falsas alarmas.

Validación y prueba no coinciden porque son sesiones distintas y el umbral es sensible a eso
(Figura 35). En la práctica, el umbral debe recalibrarse con los datos del piloto en Colombia antes
de activar las alertas. En una flota real, 25 falsas alarmas por cada 1.000 cuadros también serían
demasiadas si se analizan varios cuadros por segundo. Por eso conviene disparar la alerta solo
cuando la conducta se mantiene durante varios cuadros seguidos; el modelo actual no hace ese
suavizado temporal.

![Figura 35]({{ '/assets/m2/m2_finetune_alertas.png' | relative_url }})

*Figura 35.* Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes en función del
umbral de alerta. *Fuente:* elaboración propia.

**2. Generalización a una flota colombiana.** Hipótesis sobre cómo cambiaría el desempeño:
- **Posición del volante.** En Bangladés se conduce por la izquierda con el volante a la derecha;
  en Colombia es al revés. La postura del conductor queda espejada respecto a la cámara, y el
  desempeño debería caer si no se reentrena.
- **Cámara y encuadre.** Los datos son sobre todo cuadros de 640 × 480 de un mismo tipo de
  grabación. Una cámara fija de cabina da otro ángulo y otra distancia, y de noche imágenes
  infrarrojas en escala de grises. El F1 por fuente (Figura 33) da una primera idea de cuánto cae
  el modelo con otro tipo de imagen.
- **Vehículos y conductores distintos:** otros modelos de bus y buseta, otra vestimenta y otro tipo
  de teléfonos.
- **Cifra de partida optimista.** El experimento de fuga muestra que el modelo aprovecha el
  escenario de la sesión. Con conductores y vehículos nuevos, lo esperable es un desempeño por
  debajo de 0,884, no por encima.

Propuesta de validación antes de implementar:
1. Una prueba piloto con cámaras instaladas en 5 a 10 vehículos, con el modelo en **modo sombra**:
   registra pero no alerta.
2. Etiquetar a mano una muestra de los cuadros capturados, por ejemplo unos 2.000 estratificados por
   hora del día y tipo de vehículo, y medir F1 macro, falsas alarmas y distracciones no detectadas.
3. Reentrenar con esos datos y probar el volteo horizontal como aumento de datos.
4. Activar las alertas solo si el desempeño local alcanza el nivel acordado.

**3. Medidas preventivas además de la alerta.** Las tres conductas con alerta suman el 58,6 % del
conjunto: escribir (21,5 %), hablar (20,8 %) y otras (16,3 %). Las dos primeras dependen del
teléfono, y `other_activities` es justo la clase que el modelo detecta peor (Tabla 15). Por eso
se proponen:
- **política de teléfono guardado** durante la marcha, con soporte de manos libres obligatorio
  para las llamadas autorizadas. Ataca las dos conductas más frecuentes sin depender del modelo;
- **pausas programadas** en rutas largas, contra la somnolencia, que el modelo no detecta bien;
- **formación a los conductores** con los registros de su propio turno;
- **revisión semanal** de los vehículos y turnos con más alertas;
- **ubicar la cámara para que vea siempre las manos y el rostro**, porque los errores del modelo
  vienen sobre todo de ángulos que los ocultan.

## 4.11 Discusión y aprendizajes

- **Qué aportó la red.** El ajuste fino de una red preentrenada es claramente superior a la
  referencia (+0,21 de F1 macro) y a la red desde cero (+0,18), con poca variabilidad entre
  semillas y menos tiempo de cómputo que la red desde cero. En este problema, la red neuronal sí
  justifica su complejidad.
- **La partición importa más que la arquitectura.** Una partición aleatoria habría reportado un F1
  de 0,956 en lugar de 0,886. Esa diferencia de 0,069 es del mismo orden que la ventaja de cualquier
  ajuste de hiperparámetros.
- **El conjunto tiene límites propios.** 70 % de las imágenes tienen duplicados, 68 duplicados
  tienen etiquetas contradictorias y la clase `other_activities` mezcla conductas distintas. El
  techo de desempeño viene en parte de los datos.
- **Redes desde cero con pocos datos.** Con ~5.000 imágenes de entrenamiento en 150 sesiones son
  inestables (0,565 a 0,779 según la semilla). Por eso conviene reportar 30 semillas y no una.
- **El umbral no se traslada de un conjunto de sesiones a otro.** El umbral de mínimo costo cambió
  de 0,8 en validación a 0,55 en prueba. En producción hay que recalibrarlo con datos locales y
  monitorearlo.
- **El modelo mira donde debe.** Según Grad-CAM, el modelo se apoya en la cara y las manos. Sus
  errores vienen sobre todo de ángulos en los que esas regiones no se ven. Para la implementación,
  la ubicación de la cámara importa tanto como el modelo: debe ver siempre las manos y el rostro.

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

Afridi, … (2024). *Multi-Class Driver Behavior Image Dataset* [Conjunto de datos]. Mendeley Data.
https://doi.org/10.17632/mzb4b6dff3.1 (PENDIENTE: completar autores y la referencia del artículo en
*Data in Brief*, https://doi.org/10.1016/j.dib.2025.111529)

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
remunerado de algunos días festivos*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale
hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition*
(pp. 248–255). https://doi.org/10.1109/CVPR.2009.5206848

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
Economic Statistics, 13*(3), 253–263.

Gardner, E. S., Jr., & McKenzie, E. (1985). Forecasting trends in time series. *Management
Science, 31*(10), 1237–1246.

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En
*2016 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778).
https://doi.org/10.1109/CVPR.2016.90

Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs)* (arXiv:1606.08415).
arXiv. https://doi.org/10.48550/arXiv.1606.08415

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R.,
Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *2019 IEEE/CVF
International Conference on Computer Vision* (pp. 1314–1324). https://doi.org/10.1109/ICCV.2019.00140

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy.
*International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by
reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine
Learning* (pp. 448–456). PMLR.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *International
Conference on Learning Representations*.

Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50.
https://doi.org/10.2307/1913643

Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. En
*International Conference on Learning Representations*.

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *International
Conference on Learning Representations*.

McCulloch, W. S., & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity.
*Bulletin of Mathematical Biophysics, 5*(4), 115–133. https://doi.org/10.1007/BF02478259

Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. En
*Proceedings of the 27th International Conference on Machine Learning* (pp. 807–814).

Prechelt, L. (1998). Early stopping — but when? En G. B. Orr & K.-R. Müller (Eds.), *Neural
networks: Tricks of the trade* (pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by
back-propagating errors. *Nature, 323*(6088), 533–536. https://doi.org/10.1038/323533a0

Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic
forecasting with autoregressive recurrent networks. *International Journal of Forecasting,
36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM:
Visual explanations from deep networks via gradient-based localization. En *2017 IEEE
International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A
simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research,
15*(56), 1929–1958.

Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la
modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia.
https://www.datos.gov.co/resource/eh75-8ah6

Sutskever, I., Martens, J., Dahl, G., & Hinton, G. (2013). On the importance of initialization and
momentum in deep learning. En *Proceedings of the 30th International Conference on Machine
Learning* (pp. 1139–1147). PMLR.

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception
architecture for computer vision. En *2016 IEEE Conference on Computer Vision and Pattern
Recognition* (pp. 2818–2826). https://doi.org/10.1109/CVPR.2016.308

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural
networks. En *Proceedings of the 36th International Conference on Machine Learning* (pp.
6105–6114). PMLR.

Ward, J. H., Jr. (1963). Hierarchical grouping to optimize an objective function. *Journal of the
American Statistical Association, 58*(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845

Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. *Management
Science, 6*(3), 324–342.

Yu, K., & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters,
54*(4), 437–447.

Zauner, C. (2010). *Implementation and benchmarking of perceptual image hash functions* [Tesis de
maestría, Upper Austria University of Applied Sciences].
