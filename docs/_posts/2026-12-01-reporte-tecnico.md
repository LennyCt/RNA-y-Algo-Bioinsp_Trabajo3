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

**Equipo:** Lenny Alejandro Carvajal Taborda y Diego Fernando Juajibioy Chavez ·
**Curso:** Redes neuronales y algoritmos bioinspirados, 2026-02 ·
**Repositorio:** [github.com/LennyCt/RNA-y-Algo-Bioinsp_Trabajo3](https://github.com/LennyCt/RNA-y-Algo-Bioinsp_Trabajo3) ·
**Aplicación:** <https://rna-y-algo-bioinsptrabajo3-3kbdlbmhjnnbxuzh4847df.streamlit.app> ·
**Video:** PENDIENTE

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
- En el módulo 3: ReLU en las capas ocultas de las dos torres; sigmoide sobre el puntaje
  $$s(u,i)$$ en las pérdidas BCE y BPR, y *softmax* sobre los puntajes del lote en la pérdida
  *softmax* (sección 5.7).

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
optimización, y con él la capacidad de memorizar. Las curvas de aprendizaje (Figuras 9, 10, 28 y 29)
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

La Tabla 1 describe las variables del conjunto según su diccionario de datos.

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

Los municipios se identifican con la codificación de la División Político-Administrativa (DIVIPOLA)
del DANE: dos dígitos de departamento y tres de municipio (DANE, s. f.-a). Las rutas analizadas unen
Bogotá (`11001`), Villavicencio (`50001`), Medellín (`05001`), Rionegro (`05615`), Pereira (`66001`),
Armenia (`63001`) y La Tebaida (`63401`).

La Tabla 2 resume los registros descargados y los que se usaron.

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
  origen en Cali y destino `47570`, que en la DIVIPOLA corresponde a Puebloviejo, un municipio
  pequeño del Magdalena (DANE, s. f.-b). Que una ruta Cali–Puebloviejo sea la segunda del país por
  pasajeros no es creíble, así que se excluyó del análisis como probable error de codificación.
- **Regreso ausente.** Para 2 de las 4 parejas de rutas analizadas, el municipio de destino no
  tiene registros `ORIGEN`. Probablemente allí no hay una terminal habilitada que reporte.

La Tabla 3 lista las rutas analizadas.

**Tabla 3.** Rutas analizadas.

| Ruta (DIVIPOLA) | Descripción | Pasajeros/día (media) | Clase dominante | Regreso en los datos |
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
el paro nacional que comenzó el 28 de abril de 2021, con bloqueos de vías en varias regiones
(Botero, 2021). Ahí no falla el reporte: la caída es real, pero
excepcional y no predecible con 30 días de anticipación, así que también se excluye del entrenamiento.

**Datos anómalos.** Los despachos con cero pasajeros se conservan: el vehículo salió y simplemente
no abordó nadie en la terminal. Los registros con más pasajeros por despacho que la capacidad de la
clase se marcan. Los días atípicos se detectan con una puntuación robusta sobre
$$\log(1+y)$$ frente a la mediana móvil de 28 días (umbral 5 MAD), excluyendo festivos y
temporadas. Se marcan pero no se modifican.

## 3.4 Análisis descriptivo

La Figura 1 muestra los pasajeros diarios de las seis rutas, con los días imputados y los atípicos.

![Figura 1]({{ '/assets/m1/m1_series_rutas.png' | relative_url }})

*Figura 1.* Pasajeros por día de las seis rutas analizadas, con la media móvil de 7 días, los días
imputados y los atípicos. *Fuente:* elaboración propia con datos de Superintendencia de Transporte (2026).

La Figura 2 resume la demanda mensual y marca el periodo de recuperación posterior a la pandemia.

![Figura 2]({{ '/assets/m1/m1_mensual.png' | relative_url }})

*Figura 2.* Pasajeros por mes y periodo de recuperación posterior a la pandemia. *Fuente:* elaboración propia.

La Figura 3 separa la serie de Villavicencio → Bogotá en tendencia, estacionalidad semanal, estacionalidad anual y residuo.

![Figura 3]({{ '/assets/m1/m1_descomposicion_50001-11001.png' | relative_url }})

*Figura 3.* Descomposición MSTL (Bandara et al., 2021) de $$\log(1+y)$$ en tendencia,
estacionalidad semanal, estacionalidad anual y residuo para Villavicencio → Bogotá, en el tramo
continuo más largo sin huecos (2021–2023). *Fuente:* elaboración propia.

La Figura 4 compara la demanda de cada día de la semana con el promedio de cada ruta.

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

La Tabla 4 resume en cuántas rutas se confirma cada hipótesis.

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
puente, así que el modelo reparte el efecto entre ellas.

El signo del IRR del festivo en la Figura 5 muestra el mecanismo. El efecto es significativo en 5
de las 6 rutas, pero solo es positivo en Villavicencio → Bogotá (IRR 1,19): el lunes festivo es el
día de regreso a la capital. En las otras cuatro es negativo:
- Bogotá → Villavicencio (0,81): quien sale de Bogotá viaja el día previo al festivo, con IRR 1,41;
- Medellín → Rionegro (0,80) y Armenia → La Tebaida (0,70): son rutas de viaje al trabajo;
- Armenia → Pereira (0,92).

El festivo no "aumenta la demanda": la desplaza al día anterior o al siguiente según el sentido de
la ruta. Por eso un modelo con indicadores de festivo, día previo y puente captura mejor la
temporada que un único indicador de "día especial".

## 3.5 Variables exógenas

Todas las variables exógenas son de calendario y se conocen con años de anticipación:

- **Festivos:** calculados con la Ley 51 de 1983, que traslada varios festivos al lunes siguiente
  (Congreso de la República de Colombia, 1983), y con la fecha de Pascua.
- **Puentes y días previos:** derivados de los festivos.
- **Semana Santa** (domingo de Ramos a domingo de Resurrección).
- **Temporadas:** fin de año, vacaciones escolares y receso de octubre.
- **Calendario anual:** armónicos del día del año.

El calendario generado queda guardado en el repositorio (`outputs/datos/calendario.csv`).

## 3.6 Partición y modelos de referencia

La Tabla 5 define los periodos de entrenamiento, validación y prueba.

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

Las Figuras 6 y 7 muestran el MASE de validación de las 30 configuraciones de cada red.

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

La Figura 8 muestra las dos redes finales. El MLP concatena 14 días de historia escalada, el
calendario de los 30 días futuros (18 variables por día) y un *embedding* de la ruta de dimensión 4.
Usa una sola capa oculta de 64 neuronas con GELU y *dropout* de 0,2, y tiene 39.700 parámetros. La
red secuencial resume 28 días de historia y calendario pasado con una GRU de 128 unidades, y luego
sigue la misma cabeza con ReLU. Tiene 104.212 parámetros, de los que 57.216 son de la GRU. Las dos
redes producen, para cada uno de los 30 días, una media positiva y un P90 que nunca es menor que la
media (sección 3.6).

![Figura 8]({{ '/assets/m1/m1_arquitectura_mlp.png' | relative_url }})
![Figura 8]({{ '/assets/m1/m1_arquitectura_seq.png' | relative_url }})

*Figura 8.* Arquitectura de las redes finales del módulo 1: MLP global (arriba) y red secuencial
con GRU (abajo). Se indican las dimensiones de cada capa, las activaciones y los parámetros
entrenables (`models/modulo1/arquitectura.py`). *Fuente:* elaboración propia.

![Figura 9]({{ '/assets/m1/m1_curvas_mlp.png' | relative_url }})

*Figura 9.* Curvas de aprendizaje del MLP final. La línea punteada marca la época que se conservó
por parada temprana. *Fuente:* elaboración propia.

![Figura 10]({{ '/assets/m1/m1_curvas_seq.png' | relative_url }})

*Figura 10.* Curvas de aprendizaje de la red secuencial final. *Fuente:* elaboración propia.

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

La Tabla 6 compara los modelos en prueba.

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

La Figura 11 compara la variabilidad de las redes en 30 semillas con las referencias deterministas.

![Figura 11]({{ '/assets/m1/m1_semillas.png' | relative_url }})

*Figura 11.* MASE de prueba de las redes en 30 semillas (cajas) frente a las referencias
deterministas (líneas). *Fuente:* elaboración propia.

La Tabla 8 separa el error por tramo de horizonte.

**Tabla 8.** MASE de prueba por tramo de horizonte.

| Modelo | Días 1–7 | Días 8–14 | Días 15–30 |
|---|---|---|---|
| Ingenuo estacional | 1,113 | 1,208 | 1,211 |
| Holt-Winters | 0,915 | 0,939 | 1,032 |
| Regresión lineal | 0,920 | 0,909 | 0,894 |
| MLP (media de 30 semillas) | 0,881 | 0,844 | 0,877 |
| Secuencial (media de 30 semillas) | 0,883 | 0,840 | 0,873 |

*Fuente:* elaboración propia.

La Figura 12 muestra cómo cambia el error con el día de horizonte.

![Figura 12]({{ '/assets/m1/m1_error_horizonte.png' | relative_url }})

*Figura 12.* MASE de prueba por día de horizonte, para cada modelo. *Fuente:* elaboración propia.

La Figura 13 ilustra un pronóstico de 30 días frente a la demanda real.

![Figura 13]({{ '/assets/m1/m1_pronostico_rutas.png' | relative_url }})

*Figura 13.* Pronóstico de la mejor red y de la mejor referencia frente a la demanda real, con la
banda hasta el P90, desde el origen del 31 de diciembre de 2025 (regreso de fin de año sombreado).
*Fuente:* elaboración propia.

**Lectura de los resultados.**

- **Mejora pequeña pero estable.** Las redes mejoran a la regresión lineal en cerca de 4 % de MASE
  y 2 % de MAE. Es estable entre semillas: la GRU le gana a la regresión lineal en las 30 y el MLP
  en 29.
- **En validación ganó la regresión lineal** (0,941 frente a 0,965 y 0,970). La ventaja de las
  redes tiene el mismo tamaño que la diferencia entre periodos, así que no es robusta.
- **El horizonte casi no degrada el error** en los modelos con calendario. La señal principal es el
  calendario, conocido de antemano, y no los rezagos. Holt-Winters, que no usa calendario, sí
  empeora en los días 15 a 30.
- **El P90 de las redes está mejor calibrado:** cubre 0,90, el valor nominal. Las referencias
  cubren entre 0,92 y 0,93, es decir, su banda es más ancha.

## 3.9 Preguntas de negocio

Los parámetros operativos están en `config.yaml` (`operacion`). Capacidad por clase de vehículo,
ocupación objetivo de 0,85, 18 horas de operación, 0,5 h de alistamiento por salida y tiempos de
viaje por ruta.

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

La Figura 14 muestra los vehículos y los conductores en servicio que exige cada día del plan.

![Figura 14]({{ '/assets/m1/m1_flota_30_dias.png' | relative_url }})

*Figura 14.* Vehículos y conductores en servicio requeridos por día durante los 30 días
pronosticados, por par de rutas. *Fuente:* elaboración propia.

La Figura 15 resume la sensibilidad de la flota a cada parámetro operativo.

![Figura 15]({{ '/assets/m1/m1_sensibilidad.png' | relative_url }})

*Figura 15.* Cambio en los vehículos-día al variar cada parámetro operativo ±10 %, y efecto de una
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
Los dos límites salen de la norma:
- **Jornada diaria (10 h).** El artículo 56 del Decreto 1393 de 1970 prohíbe a las empresas de
  transporte fijar a los conductores jornadas diarias de más de 10 horas, por razones de seguridad
  pública. La Corte Suprema de Justicia (2004) lo aplicó a un conductor de buses y lo trató como la
  jornada ordinaria del sector.
- **Jornada semanal (42 h).** La Ley 2101 de 2021, vigente desde el 15 de julio de 2021, modificó
  el artículo 161 del Código Sustantivo del Trabajo y fijó la jornada máxima en 42 horas semanales.
  Su artículo 3 aplica la reducción de forma gradual: una hora menos a los dos años, otra a los tres
  y dos por año desde el cuarto, hasta llegar a 42 horas. El último escalón rige desde el 15 de
  julio de 2026 (Congreso de la República de Colombia, 2021).

Antes de usar la plantilla, el área jurídica de la empresa debe confirmar qué reglas aplican a sus
contratos y si hay convenciones colectivas más estrictas.

**3. Valor del pronóstico.** Se dimensionó cada plan de 30 días del periodo de prueba con la media
o con el P90, y se comparó con la demanda real.

La Tabla 9 traduce cada plan a pasajeros sin atender y vehículos sobrantes.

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

![Figura 16]({{ '/assets/m1/m1_valor_pronostico.png' | relative_url }})

*Figura 16.* Costo de cada opción según la razón entre el costo de un pasajero sin atender y el de
un vehículo-día sobrante. *Fuente:* elaboración propia.

- **Media o P90.** Dimensionar con el P90 reduce los pasajeros sin atender de 2,7–3,3 % a 0,8–1,3 %,
  a cambio de unos 400 vehículos-día sobrantes más por plan. Con costos asimétricos, el cuantil
  óptimo es $$c_{\text{falta}}/(c_{\text{falta}} + c_{\text{sobra}})$$ (problema del vendedor de
  periódicos). La Figura 16 muestra en qué razón de costos conviene cada opción.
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
vehículo propio. Los costos reales de arriendo y de capital no están en los datos. Con ellos, la
comparación se hace cambiando `operacion.costos` en `config.yaml`, sin tocar el código.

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

¿Qué aportó la red neuronal frente a la referencia? Los aprendizajes del módulo son:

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

> Estado de esta sección: todos los resultados son de las corridas reales.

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
Data y descrito por sus autores en *Data in Brief* (Afridi et al., 2025). Contiene
imágenes de conductores de carros particulares y buses públicos tomadas con celulares en Dhaka
(Bangladés), en cinco clases: conducción segura (`safe_driving`), giro (`turning`), escribir en el
teléfono (`texting_phone`), hablar por teléfono (`talking_phone`) y otros comportamientos riesgosos
(`other_activities`: beber, voltear hacia atrás, somnolencia).

**Cómo se construyó, según los autores** (Afridi et al., 2025):
- **Captura.** Las fotos se tomaron en octubre de 2024 en la zona de Savar (Dhaka) con dos
  celulares personales, un iPhone 11 y un Moto Edge 50 Fusion. Se capturaron en carros
  particulares y buses públicos, de día, con poca luz y de noche.
- **Conductores.** El artículo reporta 178 conductores de 20 a 50 años, observados entre 1 y 2 horas
  diarias durante 30 días, con consentimiento informado.
- **Etiquetado.** Cada imagen se etiquetó a mano en una de las cinco clases.

El artículo tiene inconsistencias que afectan el modelado:
- **Resolución.** Declara imágenes de 400 × 600 píxeles, pero 6.629 de los archivos son de 640 × 480
  (sección 4.3).
- **Aumento de datos.** Describe un aumento en línea durante el entrenamiento (rotación de hasta 15°,
  volteo horizontal, brillo y recorte aleatorio) y un preprocesamiento (filtro de mediana,
  ecualización de histograma, 224 × 224). También dice que las imágenes aumentadas se guardaron en
  las mismas carpetas de clase, sin aclarar si esas copias están en el conjunto publicado.
- **Identidad del conductor.** El conjunto no trae el id del conductor ni de la sesión, aunque el
  artículo habla de 178 personas.

Por esa ambigüedad sobre el aumento y la identidad, la partición agrupa por sesión y elimina los
casi duplicados (sección 4.4). Así se evita que una copia aumentada de una imagen de prueba quede en
entrenamiento.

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

La Figura 17 muestra cuántas imágenes tiene cada clase y la Figura 18, un ejemplo de cada una.

![Figura 17]({{ '/assets/m2/m2_imgs_por_clase.png' | relative_url }})

*Figura 17.* Número de imágenes por clase. *Fuente:* elaboración propia con datos de Afridi et al. (2024).

![Figura 18]({{ '/assets/m2/m2_ejemplos_por_clase.png' | relative_url }})

*Figura 18.* Ejemplos representativos de cada clase. *Fuente:* Afridi et al. (2024).

## 4.3 Análisis descriptivo

**Balance de clases.** El conjunto está moderadamente balanceado (Tabla 10): la clase más grande
(`safe_driving`, 1.679) tiene 1,4 veces las imágenes de la más pequeña (`other_activities`, 1.184).
No se usaron pesos por clase. El F1 macro, que pesa igual a todas las clases, es la métrica principal.

**Iluminación.** El brillo medio es parecido en todas las clases: de 0,360 (`texting_phone`) a
0,388 (`other_activities`), en una escala de 0 a 1 (Figura 19). La iluminación varía entre
imágenes, pero no distingue las clases, así que el modelo no puede usarla como atajo.

![Figura 19]({{ '/assets/m2/m2_brillo_por_clase.png' | relative_url }})

*Figura 19.* Distribución del brillo medio de las imágenes por clase. *Fuente:* elaboración propia.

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
  fondo, a menudo en varias clases (Figura 20).

![Figura 20]({{ '/assets/m2/m2_ejemplos_duplicados.png' | relative_url }})

*Figura 20.* Pares de imágenes duplicadas o casi idénticas detectadas. *Fuente:* elaboración propia.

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
más cercano en entrenamiento (`splits/verificacion.json`, Figura 22). La menor distancia de Hamming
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

La Figura 21 muestra cómo quedan repartidas las clases en cada partición.

![Figura 21]({{ '/assets/m2/m2_distribucion_particiones.png' | relative_url }})

*Figura 21.* Distribución de imágenes por clase y por partición. *Fuente:* elaboración propia.

![Figura 22]({{ '/assets/m2/m2_verificacion_fuga.png' | relative_url }})

*Figura 22.* Distancia de cada imagen de validación y prueba a su vecino más cercano en
entrenamiento, frente a los umbrales de duplicado. *Fuente:* elaboración propia.

La Figura 23 muestra ejemplos de los grupos por sesión: cada fila debe ser una misma sesión.

![Figura 23]({{ '/assets/m2/m2_ejemplos_grupos.png' | relative_url }})

*Figura 23.* Ejemplos de grupos por sesión (cada fila es un grupo). *Fuente:* elaboración propia.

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

Las Figuras 24 y 25 muestran el F1 macro de validación de las configuraciones de cada familia.

![Figura 24]({{ '/assets/m2/m2_busqueda_scratch.png' | relative_url }})

*Figura 24.* F1 macro de validación de las 20 configuraciones de la red desde cero. *Fuente:* elaboración propia.

![Figura 25]({{ '/assets/m2/m2_busqueda_finetune.png' | relative_url }})

*Figura 25.* F1 macro de validación de las 20 configuraciones del ajuste fino. *Fuente:* elaboración propia.

**Configuraciones elegidas:**
- **Red desde cero** (F1 de validación 0,798; 4.689.861 parámetros; búsqueda de 4.169 s): canales
  64-128-256-512, dropout 0,1, suavizado de etiquetas 0,1, AdamW con tasa de aprendizaje 0,001 sin
  decaimiento de pesos, rotación de 10° y sin variación de color.
- **Ajuste fino** (F1 de validación 0,882; 11.179.077 parámetros; búsqueda de 1.908 s): ResNet-18,
  tasa de aprendizaje 0,001 para la cabeza y 0,0001 para el cuerpo (factor 0,1), dropout 0,2,
  decaimiento de pesos 0,0001, rotación de 20° y variación de color de 0,2.

Ganó ResNet-18, la red base más simple de las tres. El suavizado de etiquetas ayudó a la red desde
cero, lo que es coherente con el ruido de etiquetado de la sección 4.3.

Las Figuras 26 y 27 detallan las arquitecturas finales, con sus dimensiones, activaciones y parámetros.

![Figura 26]({{ '/assets/m2/m2_arquitectura_scratch.png' | relative_url }})

*Figura 26.* Arquitectura de la red desde cero: capas, dimensiones, activaciones y parámetros
entrenables. *Fuente:* elaboración propia.

![Figura 27]({{ '/assets/m2/m2_arquitectura_finetune_resnet18.png' | relative_url }})

*Figura 27.* Arquitectura de la red con ajuste fino (ResNet-18 y cabeza nueva). *Fuente:* elaboración propia.

![Figura 28]({{ '/assets/m2/m2_scratch_curvas.png' | relative_url }})

*Figura 28.* Curvas de aprendizaje de la red desde cero, con la época de parada temprana.
*Fuente:* elaboración propia.

![Figura 29]({{ '/assets/m2/m2_finetune_curvas.png' | relative_url }})

*Figura 29.* Curvas de aprendizaje de la red con ajuste fino. *Fuente:* elaboración propia.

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

La Tabla 13 compara los modelos en prueba.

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

La Tabla 14 resume la variabilidad de las redes en 30 semillas.

**Tabla 14.** Variabilidad en 30 semillas (prueba).

| Red | F1 macro: media | Desviación | Mínimo | Máximo | Exactitud: media | Mejor época (media) | Segundos por corrida |
|---|---|---|---|---|---|---|---|
| Red desde cero | 0,706 | 0,048 | 0,565 | 0,779 | 0,732 | 11,1 | 282 |
| Ajuste fino | 0,884 | 0,013 | 0,847 | 0,901 | 0,889 | 9,1 | 112 |

*Fuente:* elaboración propia (`runs/seeds_*/resumen.json`).

![Figura 30]({{ '/assets/m2/m2_comparacion_semillas.png' | relative_url }})

*Figura 30.* F1 macro de prueba de las redes en 30 semillas (cajas) frente a la regresión
logística determinista (línea). *Fuente:* elaboración propia (`comparar.py`).

**Lectura de los resultados.**
- **El ajuste fino domina** (Figura 30). Su F1 macro (0,884) supera en **0,21** a la regresión logística sobre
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

Con el ajuste fino (Tabla 15 y Figura 31), las tres hipótesis se mantienen en el mismo orden, con
errores mucho menores:
- **`other_activities` sigue siendo la clase más difícil** (F1 de 0,773 frente a más de 0,90 en
  las demás). Es una clase heterogénea, y sus errores van sobre todo hacia otras clases.
- **El problema de `talking_phone` sigue siendo de sensibilidad** (0,892), mientras que su
  precisión es alta (0,965): el modelo pierde llamadas, pero casi nunca las inventa.
- **`safe_driving` tiene la precisión más baja después de `other_activities`** (0,872) y una
  sensibilidad alta (0,935). Algunas conductas se clasifican como conducción segura. Para el
  negocio es el error más costoso, porque son distracciones que no generan alerta.

La matriz de confusión (Figura 31) confirma de dónde vienen esos falsos `safe_driving`: de
`other_activities` y de `talking_phone`. Son justo las dos clases con menor sensibilidad, así que
ese patrón explica buena parte de las distracciones que no generarían alerta.

![Figura 31]({{ '/assets/m2/m2_finetune_matriz_confusion.png' | relative_url }})

*Figura 31.* Matriz de confusión del mejor modelo (ajuste fino) en el conjunto de prueba.
*Fuente:* elaboración propia.

La Figura 32 muestra aciertos del modelo final con su probabilidad.

![Figura 32]({{ '/assets/m2/m2_finetune_aciertos.png' | relative_url }})

*Figura 32.* Diez imágenes de prueba bien clasificadas, con su clase real y la probabilidad
asignada. *Fuente:* elaboración propia con imágenes de Afridi et al. (2024).

![Figura 33]({{ '/assets/m2/m2_finetune_errores.png' | relative_url }})

*Figura 33.* Diez imágenes de prueba mal clasificadas. *Fuente:* elaboración propia con imágenes de
Afridi et al. (2024).

Muchos errores de la Figura 33 son imágenes tomadas desde un ángulo en el que no se ven las manos
ni el teléfono: el brazo, el volante o el propio cuerpo del conductor los tapan. Sin esa evidencia
visual, una llamada o una actividad se parece a conducir normalmente, y el modelo elige
`safe_driving`. Coincide con las confusiones de la matriz: `talking_phone` y `other_activities`
hacia `safe_driving`. Es un límite de la información en la imagen, más que del modelo. Una segunda
cámara o una cámara ubicada para ver siempre las manos reduciría este error. Una parte menor puede
deberse al ruido de etiquetado (68 duplicados con etiquetas distintas, sección 4.3).

![Figura 34]({{ '/assets/m2/m2_finetune_por_fuente.png' | relative_url }})

*Figura 34.* F1 macro por fuente de imagen (cuadros de 640 × 480, PNG con fecha, fotos de
celular). *Fuente:* elaboración propia.

## 4.9 Interpretabilidad

Se usó Grad-CAM (Selvaraju et al., 2017) sobre la última capa convolucional del mejor modelo, en
aciertos y en errores. La pregunta es si el modelo mira al conductor y al teléfono o al fondo del
vehículo.

La Figura 35 muestra los mapas Grad-CAM sobre aciertos y errores.

![Figura 35]({{ '/assets/m2/m2_finetune_gradcam.png' | relative_url }})

*Figura 35.* Mapas Grad-CAM sobre aciertos y errores del mejor modelo. *Fuente:* elaboración propia.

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

La Tabla 16 muestra el efecto del umbral sobre las falsas alarmas y las distracciones no detectadas.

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
(Figura 36). En la práctica, el umbral debe recalibrarse con los datos del piloto en Colombia antes
de activar las alertas. En una flota real, 25 falsas alarmas por cada 1.000 cuadros también serían
demasiadas si se analizan varios cuadros por segundo. Por eso conviene disparar la alerta solo
cuando la conducta se mantiene durante varios cuadros seguidos; el modelo actual no hace ese
suavizado temporal.

![Figura 36]({{ '/assets/m2/m2_finetune_alertas.png' | relative_url }})

*Figura 36.* Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes en función del
umbral de alerta. *Fuente:* elaboración propia.

**2. Generalización a una flota colombiana.** Hipótesis sobre cómo cambiaría el desempeño:
- **Posición del volante.** En Bangladés se conduce por la izquierda con el volante a la derecha;
  en Colombia es al revés. La postura del conductor queda espejada respecto a la cámara, y el
  desempeño debería caer si no se reentrena.
- **Cámara y encuadre.** Los datos son sobre todo cuadros de 640 × 480 de un mismo tipo de
  grabación. Una cámara fija de cabina da otro ángulo y otra distancia, y de noche imágenes
  infrarrojas en escala de grises. El F1 por fuente (Figura 34) da una primera idea de cuánto cae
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

## 5.1 Caso de uso

La empresa abrirá una línea de turismo internacional con destinos en India y quiere sugerir a cada
cliente los destinos que probablemente le interesen.

- **Momento y canal.** La recomendación se muestra en la aplicación o en el sitio web, cuando el
  cliente inicia sesión o abre la sección de turismo, y en un correo mensual de campaña.
- **Cuántos destinos (K).** Se muestran $$K = 10$$ destinos, lo que cabe en un carrusel de la
  aplicación. Las métricas se reportan también para $$K \in \{1, 3, 5, 20, 50\}$$.
- **Información disponible en ese momento.** Del cliente se conocen las preferencias que declaró al
  registrarse (dos tipos de destino), el género, el número de adultos y de niños del grupo, y su
  historial de visitas y reseñas. Del destino se conocen el tipo, el estado, la mejor temporada y la
  calificación media de popularidad. Un cliente nuevo solo tiene su perfil.
- **Decisión.** El modelo ordena el catálogo y el canal muestra los $$K$$ primeros. Un error
  cuesta poco por vez, pero si las recomendaciones fallan de forma repetida el cliente deja de
  mirarlas.

## 5.2 Datos

Se usó el *Travel Recommendation Dataset* (Mehra, s. f.), con 4 archivos (Tabla 17). Los datos
procesados están en `models/modulo3/outputs/datos/` y no incluyen el nombre ni el correo de los
usuarios.

**Tabla 17.** Conjunto de datos del Módulo 3.

| Archivo | Filas | Variables |
|---|---|---|
| `Expanded_Destinations.csv` | 1.000 destinos | `DestinationID`, `Name`, `State`, `Type`, `Popularity` (7,5–9,5), `BestTimeToVisit` |
| `Final_Updated_Expanded_Users.csv` | 999 usuarios | `UserID`, `Name`, `Email`, `Preferences` (2 tipos), `Gender`, `NumberOfAdults`, `NumberOfChildren` |
| `Final_Updated_Expanded_UserHistory.csv` | 999 visitas | `HistoryID`, `UserID`, `DestinationID`, `VisitDate`, `ExperienceRating` (1–5) |
| `Final_Updated_Expanded_Reviews.csv` | 999 reseñas | `ReviewID`, `DestinationID`, `UserID`, `Rating` (1–5), `ReviewText` |

*Fuente:* elaboración propia con datos de Mehra (s. f.).

**Interacciones.** Una visita o una reseña cuenta como interacción implícita, es decir, como señal
de interés del usuario por el destino. Ningún par usuario–destino aparece en los dos archivos, así
que hay 1.998 pares únicos. De los 999 usuarios, 858 tienen al menos una interacción, y 866 de los
1.000 destinos reciben al menos una. La densidad de la matriz usuario–destino es 0,200 %. Las
calificaciones son enteros de 1 a 5, con media de 2,96. No hay valores nulos, filas duplicadas ni
ids inexistentes.

**¿Reales o sintéticos?** La página de Kaggle no documenta el origen de los datos. El análisis
muestra patrones que solo produce un generador por programa (`preparar.py`,
`resumen_datos.json`):

- **Destinos.** Los 1.000 `DestinationID` corresponden a **solo 5 lugares** (Taj Mahal, Goa
  Beaches, Jaipur City, Kerala Backwaters y Leh Ladakh), que se repiten en ciclo: el lugar es
  `DestinationID mod 5`. El tipo, el estado y la temporada dependen solo del lugar. Lo único que
  distingue a los 200 "destinos" de un mismo lugar es un valor de `Popularity` aleatorio.
- **Usuarios.** Las preferencias siguen `UserID mod 3` (3 combinaciones de 333 usuarios cada una).
  Hay 20 nombres y 20 correos (`nombre@example.com`) para 999 usuarios.
- **Fechas.** `VisitDate` toma solo 3 valores, asignados según `HistoryID mod 3`.
- **Reseñas.** `ReviewText` toma 3 valores, asignados según `ReviewID mod 3`. El texto no
  corresponde al destino: 268 reseñas de destinos que no son de playa dicen "Loved the beaches!"
  (H7, sección 5.3).

**Qué implica.** Los datos son sintéticos. Las conclusiones sobre preferencias, métricas y
negocio valen para este generador, no para clientes reales. Sirven para validar el flujo
(partición, modelos, métricas, app), pero no para decidir una campaña real. La sección 5.3 muestra
además que las interacciones son esencialmente aleatorias.

## 5.3 Análisis descriptivo

**Distribución de las interacciones.** La cola larga es moderada (Figura 37): el 10 % de destinos
más visitado concentra el 23,6 % de las interacciones, y el índice de Gini de interacciones por
destino es 0,38. El 62 % de los usuarios con interacciones tiene solo 1 o 2. Ningún destino tiene
más de 7 interacciones, ni ningún usuario más de 7. Hay 141 usuarios y 134 destinos sin ninguna.

![Figura 37]({{ '/assets/m3/m3_cola_larga.png' | relative_url }})

*Figura 37.* Interacciones por usuario y por destino, y cola larga de los destinos ordenados por
número de interacciones, con su curva de Lorenz. *Fuente:* elaboración propia con datos de Mehra
(s. f.).

**Hipótesis sobre qué explica las preferencias.** Antes de modelar se plantearon 7 hipótesis y se
probaron con pruebas estadísticas (Tabla 18; `descriptivo.py`).

**Tabla 18.** Hipótesis sobre las preferencias y su resultado.

| Id | Hipótesis | Prueba | Resultado | ¿Se confirma? |
|---|---|---|---|---|
| H1 | Los usuarios eligen destinos del tipo que declaran preferir | $$\chi^2$$ Preferencias × Tipo; binomial | 42,3 % de coincidencia vs. 40,0 % al azar; $$p = 0{,}017$$; V de Cramér = 0,07 | Sí, con efecto mínimo |
| H2 | Califican mejor si el destino coincide con su preferencia | Mann-Whitney | 2,94 vs. 2,98; $$p = 0{,}75$$ | No |
| H3 | Los destinos con mayor `Popularity` reciben más interacciones | Spearman | $$\rho = -0{,}01$$; $$p = 0{,}72$$ | No |
| H4 | Los destinos con mayor `Popularity` reciben mejores calificaciones | Spearman | $$\rho = 0{,}03$$; $$p = 0{,}14$$ | No |
| H5 | La calificación depende del tipo, del género o de los niños | Kruskal-Wallis | $$p = 0{,}74$$; $$0{,}49$$; $$0{,}73$$ | No |
| H6 | Un usuario repite el tipo de destino más que el azar | Permutación (2.000) | 20,3 % de pares del mismo tipo vs. 20,0 %; $$p = 0{,}38$$ | No |
| H7 | El texto de la reseña describe el destino reseñado | $$\chi^2$$ Texto × Tipo | $$p = 0{,}88$$ | No |

*Fuente:* elaboración propia.

Solo se confirma H1, y con un efecto muy pequeño (Figura 38). Además, la asociación no sigue del
todo a la preferencia: el grupo "City, Historical" no visita más ciudades ni sitios históricos. El
exceso viene de "Beaches, Historical" hacia Historical y de "Nature, Adventure" hacia Nature.
H6 es la base del filtrado colaborativo: si un usuario no repite gustos, su historial no predice su
próxima elección. Su rechazo anticipa que ningún modelo colaborativo superará al azar. La
calificación tampoco tiene estructura (Figura 39): se reparte casi uniforme de 1 a 5 en todos los
tipos.

![Figura 38]({{ '/assets/m3/m3_preferencias_vs_tipo.png' | relative_url }})

*Figura 38.* Interacciones según la preferencia declarada y el tipo de destino (el color es el
residuo de Pearson) y fracción de interacciones con un tipo preferido frente a la esperada al azar.
*Fuente:* elaboración propia.

![Figura 39]({{ '/assets/m3/m3_calificaciones.png' | relative_url }})

*Figura 39.* Distribución de la calificación por tipo de destino y según si el destino coincide con
la preferencia. *Fuente:* elaboración propia.

## 5.4 Partición

No hay fechas útiles: `VisitDate` tiene 3 valores asignados en ciclo y las reseñas no tienen fecha.
Por eso la partición no es temporal, sino por usuario (`particion.py`, semilla 42):

1. **Usuarios nuevos.** El 15 % de los usuarios con interacciones (129 usuarios, 280
   interacciones) se aparta completo. Simula clientes sin historial y sirve para la pregunta de
   negocio 1.
2. **Leave-one-out aleatorio** para el resto. A cada usuario con 2 o más interacciones se le aparta
   una para prueba (525 usuarios). A cada usuario con 3 o más, otra para validación (280). Las
   demás (913) van a entrenamiento.

El código verifica que ningún par usuario–destino de validación o prueba esté en entrenamiento y que
ningún usuario nuevo aparezca en entrenamiento. Al evaluar se excluyen de la lista los destinos que
el usuario ya tiene. 208 de los 525 destinos de prueba nunca aparecen en entrenamiento. Para un
modelo puramente colaborativo esos destinos son irrecomendables; solo las variables de contenido
pueden ubicarlos.

**Pocas y muchas interacciones.** Se llama "pocas" a los usuarios con 1 interacción de
entrenamiento (413 de los 525 de prueba) y "muchas" a los que tienen 2 o más (112). La partición deja
pocos usuarios con historial largo, porque el 62 % tiene 1 o 2 interacciones en total.

## 5.5 Modelos de referencia

Todos los modelos usan las mismas particiones, la misma exclusión de destinos ya vistos y la misma
evaluación (`evaluacion.py`).

- **Aleatorio.** Ordena el catálogo al azar. Marca el nivel de azar: con 1 destino relevante entre
  unos 998 candidatos, $$\mathbb{E}[\text{Recall@10}] \approx 10/998 = 0{,}010$$.
- **Popularidad.** Ordena por número de interacciones en entrenamiento, con desempate por el
  atributo `Popularity`.
- **Contenido (preferencias).** Regla sin entrenamiento: primero los destinos de un tipo preferido,
  luego por `Popularity`. Funciona igual para usuarios nuevos.
- **ItemKNN** (Sarwar et al., 2001). Similitud coseno ítem–ítem sobre la matriz binaria de
  entrenamiento, con $$k$$ vecinos y *shrinkage*. Se eligió en malla ($$k \in \{5, 20, 50, 200\}$$,
  *shrink* $$\in \{0, 10\}$$, 8 configuraciones): $$k = 20$$, *shrink* 0.
- **iALS** (Hu et al., 2008). Factorización de matrices para *feedback* implícito. Se eligió en
  malla (factores $$\in \{8, 16, 32, 64\}$$, $$\lambda \in \{0{,}01; 0{,}1; 1\}$$,
  $$\alpha \in \{1, 10, 40\}$$, 36 configuraciones): 8 factores, $$\lambda = 0{,}01$$,
  $$\alpha = 10$$.

**Desempate.** Todos los modelos suman a sus puntajes un ruido de $$10^{-6}$$ con semilla fija.
Sin él, los empates (frecuentes en popularidad y en ItemKNN con matrices tan dispersas) favorecen a
los ids bajos, y la métrica cambia sin que el modelo aprenda nada.

## 5.6 Red neuronal: modelo de dos torres

Se usó un modelo de dos torres (Covington et al., 2016; Yi et al., 2019) que, además de los ids,
recibe variables de contenido del usuario y del destino (Figura 40):

- **Torre de usuario.** *Embedding* del id del usuario concatenado con 12 variables de contenido:
  multi-*hot* de las 5 preferencias y *one-hot* de género, adultos y niños.
- **Torre de destino.** *Embedding* del id del destino concatenado con 16 variables: *one-hot* de
  tipo, estado y temporada, y `Popularity` estandarizada.
- **Puntaje.** Cada torre es un MLP con ReLU y *dropout*. El puntaje es el producto punto
  $$s(u,i) = \mathbf{e}_u^\top \mathbf{e}_i$$. Se eligió el producto punto y no un MLP sobre la
  concatenación porque, con una selección cuidadosa de hiperparámetros, el producto punto suele
  superar a la similitud aprendida por un MLP (Rendle et al., 2020). Además permite precalcular los
  vectores de los destinos.
- **Arranque en frío.** El índice 0 del *embedding* de usuario es "desconocido". Al entrenar, el
  id de cada usuario se reemplaza por 0 con probabilidad $$p_{\text{desc}}$$. Así la red aprende a
  recomendar solo con el perfil, que es lo que se usa con los usuarios nuevos.

![Figura 40]({{ '/assets/m3/m3_arquitectura.png' | relative_url }})

*Figura 40.* Arquitectura final de dos torres: dimensiones de cada capa, activaciones y parámetros
entrenables (23.104). *Fuente:* elaboración propia.

**Justificación de las decisiones.**

- **Dimensión de los *embeddings*.** Se buscó en $$\{8, 16, 32, 64\}$$. Con 913 interacciones
  de entrenamiento, un *embedding* de 64 para 1.000 usuarios y 1.000 destinos tiene 128.000
  parámetros: más de 100 por interacción. La búsqueda eligió 8, con 16.000 parámetros de
  *embedding*. Aun así, la red tiene 25 veces más parámetros que interacciones.
- **Muestreo de negativos.** Con BCE y BPR, se toman $$n_{\text{neg}} \in \{1, 4, 8\}$$
  negativos por positivo, uniformes sobre el catálogo. El muestreo es uniforme porque el catálogo
  es pequeño (1.000 destinos) y la popularidad es plana (Gini 0,38). Con *softmax*, los negativos
  son los demás destinos del lote (*in-batch*), excluyendo las repeticiones del mismo destino.
- **Función de pérdida.** Se buscó entre BCE con negativos, BPR (Rendle et al., 2009) y *softmax*
  en el lote (sección 5.7). La búsqueda eligió *softmax*.

**Búsqueda de hiperparámetros.** Se usó búsqueda aleatoria (Bergstra y Bengio, 2012) de 30
configuraciones sobre 9 dimensiones (5.832 combinaciones posibles), seleccionando por NDCG@10 de
validación. Se prefirió la búsqueda aleatoria a la búsqueda en malla porque, con pocas dimensiones
relevantes, explora más valores de cada una con el mismo presupuesto. El entrenamiento usa AdamW
(sección 2.4) con lotes de 256, hasta 60 épocas y parada temprana con paciencia de 10 sobre la
pérdida de validación. Se eligió la pérdida y no el NDCG porque, con 280 usuarios de validación,
un acierto más o menos cambia el NDCG en 0,0036, y ese ruido detendría el entrenamiento al azar.

La mejor configuración fue: *embedding* 8, salida 32, una capa oculta de 64, *dropout* 0,5,
$$p_{\text{desc}} = 0{,}5$$, *softmax*, tasa 0,01, decaimiento $$10^{-5}$$. Obtuvo NDCG@10 de
validación de 0,0079 (Figura 41). Pero las 30 configuraciones van de 0 a 0,008, con media 0,0038.
Esa dispersión es del mismo orden que el ruido de muestreo de 280 usuarios. La "mejor"
configuración se eligió en buena parte por suerte, y su ventaja en validación no se mantiene en
prueba (sección 5.8). *Softmax* tuvo la mejor media (0,0051, frente a 0,0029 de BCE y 0,0031 de
BPR), pero con 7 a 12 configuraciones por pérdida esa diferencia tampoco es concluyente. La
búsqueda tardó 15 s en CPU.

![Figura 41]({{ '/assets/m3/m3_busqueda.png' | relative_url }})

*Figura 41.* NDCG@10 de validación de las 30 configuraciones de la búsqueda aleatoria, por función
de pérdida, y su media (± desviación) según la dimensión del *embedding*. *Fuente:* elaboración
propia.

**Curvas de aprendizaje.** La pérdida de entrenamiento baja durante todas las épocas, pero la de
validación es mínima en la primera y luego sube (Figura 42). La red memoriza el ruido de
entrenamiento sin aprender nada que generalice. La parada temprana restaura los pesos de la época 1.

![Figura 42]({{ '/assets/m3/m3_curvas_aprendizaje.png' | relative_url }})

*Figura 42.* Pérdida de entrenamiento y validación, y NDCG@10 de validación por época. La línea roja
marca la época que eligió la parada temprana. *Fuente:* elaboración propia.

## 5.7 Fundamentación matemática del módulo

**Factorización de matrices para *feedback* implícito (iALS).** Sea $$r_{ui} = 1$$ si el usuario
$$u$$ interactuó con el destino $$i$$ y 0 si no. Se define la preferencia
$$p_{ui} = \mathbb{1}[r_{ui} > 0]$$ y la confianza $$c_{ui} = 1 + \alpha r_{ui}$$. El modelo
aproxima $$p_{ui} \approx \mathbf{x}_u^\top \mathbf{y}_i$$ con vectores de $$f$$ factores y
minimiza (Hu et al., 2008):

$$
\min_{X, Y} \sum_{u,i} c_{ui}\,\big(p_{ui} - \mathbf{x}_u^\top \mathbf{y}_i\big)^2
+ \lambda \Big(\sum_u \lVert \mathbf{x}_u \rVert^2 + \sum_i \lVert \mathbf{y}_i \rVert^2\Big).
$$

Con $$Y$$ fijo, el problema es una regresión ridge ponderada para cada usuario, con solución
cerrada (y lo mismo para cada destino con $$X$$ fijo):

$$
\mathbf{x}_u = \big(Y^\top C^u Y + \lambda I\big)^{-1} Y^\top C^u \mathbf{p}_u, \qquad
Y^\top C^u Y = Y^\top Y + Y^\top (C^u - I)\, Y .
$$

El término $$Y^\top Y$$ es común a todos los usuarios, y $$C^u - I$$ solo es distinto de cero en
los destinos que el usuario tiene. Por eso cada actualización cuesta $$O(f^2 n_u + f^3)$$. Se
alternan 15 iteraciones.

**Modelo de dos torres.** Para el usuario $$u$$ con contenido $$\mathbf{x}_u$$ y el destino
$$i$$ con contenido $$\mathbf{x}_i$$:

$$
\mathbf{e}_u = g_U\big([\,E_U[u]\,;\ \mathbf{x}_u\,]\big), \qquad
\mathbf{e}_i = g_I\big([\,E_I[i]\,;\ \mathbf{x}_i\,]\big), \qquad
s(u,i) = \mathbf{e}_u^\top \mathbf{e}_i ,
$$

donde $$E_U$$ y $$E_I$$ son las tablas de *embeddings* y $$g$$ es un MLP:
$$g(\mathbf{z}) = W_2\,\mathrm{Dropout}(\mathrm{ReLU}(W_1 \mathbf{z} + b_1)) + b_2$$. Si se
eliminan las variables de contenido y los MLP, queda $$s = E_U[u]^\top E_I[i]$$: es la
factorización de matrices. La red la generaliza.

**Derivación de las pérdidas a partir de un modelo probabilístico.**

- **BCE con muestreo de negativos.** Se supone que cada par observado es un ensayo de Bernoulli
  con $$P(y_{ui} = 1) = \sigma(s(u,i))$$. Los pares no observados son en su mayoría negativos, y
  como hay casi $$10^6$$, se toman $$n_{\text{neg}}$$ al azar por cada positivo. La
  log-verosimilitud negativa de un positivo $$(u,i)$$ y sus negativos $$j_1, \dots, j_n$$ es:

  $$
  \ell_{\text{BCE}} = -\log \sigma\big(s(u,i)\big) - \sum_{k=1}^{n} \log\big(1 - \sigma(s(u,j_k))\big).
  $$

- **BPR** (Rendle et al., 2009). Se modela la probabilidad de que el usuario prefiera el destino
  observado $$i$$ al no observado $$j$$ como $$P(i \succ_u j) = \sigma(s(u,i) - s(u,j))$$. Con
  una previa gaussiana sobre los parámetros, $$\theta \sim \mathcal{N}(0, \lambda^{-1} I)$$, el
  estimador MAP minimiza:

  $$
  \ell_{\text{BPR}} = -\sum_{(u,i,j)} \log \sigma\big(s(u,i) - s(u,j)\big) + \lambda \lVert\theta\rVert^2 ,
  $$

  donde el término $$\lambda\lVert\theta\rVert^2$$ es el decaimiento de pesos (sección 2.5). BPR
  optimiza el orden y no la probabilidad, que es lo que mide una métrica de ranking.

- ***Softmax* en el lote.** Se modela la elección del usuario como una categórica sobre todo el
  catálogo: $$P(i \mid u) = e^{s(u,i)} / \sum_{j} e^{s(u,j)}$$. La entropía cruzada es
  $$-s(u,i) + \log \sum_j e^{s(u,j)}$$. La suma sobre todo el catálogo se aproxima con los
  destinos del lote $$\mathcal{B}$$:

  $$
  \ell_{\text{softmax}} = -\log \frac{e^{s(u,i)}}{\sum_{j \in \mathcal{B}} e^{s(u,j)}} .
  $$

  Esta aproximación está sesgada: un destino frecuente aparece más veces como negativo y se
  penaliza de más. Yi et al. (2019) lo corrigen restando $$\log q_j$$ (la probabilidad de muestreo)
  al puntaje. Aquí no se aplicó la corrección, porque la popularidad es casi plana.

Las activaciones del módulo son ReLU en las torres y la sigmoide (en BCE y BPR) o el *softmax* (en la
pérdida en el lote) a la salida.

**Métricas.** Para el usuario $$u$$ con destinos relevantes $$R_u$$ (los de prueba) y lista
recomendada $$L_u^K$$:

$$
\text{Precision@}K = \frac{|L_u^K \cap R_u|}{K}, \qquad
\text{Recall@}K = \frac{|L_u^K \cap R_u|}{|R_u|},
$$

$$
\text{NDCG@}K = \frac{1}{\text{IDCG@}K} \sum_{p=1}^{K} \frac{\mathbb{1}[L_u^K(p) \in R_u]}{\log_2(p+1)},
\qquad \text{IDCG@}K = \sum_{p=1}^{\min(K, |R_u|)} \frac{1}{\log_2(p+1)}
$$

(Järvelin y Kekäläinen, 2002). Todas se promedian sobre usuarios. Con un solo destino relevante,
Recall@K coincide con la tasa de acierto y Precision@K $$= $$ Recall@K$$/K$$. NDCG premia además
que el acierto aparezca más arriba.

- **Cobertura del catálogo:** $$|\bigcup_u L_u^K| / |\mathcal{I}|$$, la fracción de destinos que
  alguna vez se recomiendan.
- **Concentración:** índice de Gini de las exposiciones (veces que cada destino aparece en las
  listas). Vale 0 si todos se muestran igual y se acerca a 1 si se muestran pocos.
- **Concentración por lugar:** índice de Herfindahl–Hirschman (HHI), la suma de los cuadrados de
  las participaciones de cada lugar. Con 5 lugares, 0,2 es un reparto uniforme y 1 es un solo lugar.

Los intervalos de confianza se calcularon con *bootstrap* sobre usuarios (2.000 réplicas).

## 5.8 Evaluación

**Comparación en prueba.** Ningún modelo se distingue del azar (Tabla 19, Figuras 43 y 44). El
Recall@10 de todos está entre 0,006 y 0,011, alrededor del valor esperado al azar (0,010). Los
intervalos de confianza se solapan por completo. Con un acierto en 1 de cada 100 usuarios, cada
modelo acierta a 3–6 de los 525 usuarios de prueba.

**Tabla 19.** Desempeño en prueba (semilla 42, 525 usuarios), con IC 95 % por *bootstrap* sobre
usuarios.

| Modelo | Precision@10 | Recall@10 [IC 95 %] | NDCG@10 [IC 95 %] | Cobertura@10 | Gini@10 |
|---|---|---|---|---|---|
| Aleatorio | 0,0008 | 0,008 [0,002; 0,017] | 0,0026 [0,0006; 0,0058] | 0,994 | 0,25 |
| Popularidad | 0,0010 | 0,010 [0,002; 0,019] | 0,0038 [0,0008; 0,0074] | 0,011 | 0,99 |
| Contenido (preferencias) | 0,0006 | 0,006 [0,000; 0,013] | 0,0024 [0,0000; 0,0056] | 0,027 | 0,98 |
| ItemKNN | 0,0008 | 0,008 [0,002; 0,017] | 0,0024 [0,0006; 0,0050] | 0,996 | 0,26 |
| iALS | 0,0008 | 0,008 [0,002; 0,015] | 0,0039 [0,0006; 0,0085] | 0,291 | 0,88 |
| Dos torres (red) | 0,0011 | 0,011 [0,004; 0,021] | 0,0038 [0,0011; 0,0069] | 0,149 | 0,92 |

*Fuente:* elaboración propia.

**Variabilidad entre semillas (regla de comparación justa).** Cada modelo se corrió con las
semillas 0 a 29 (Tabla 20, Figura 43). El NDCG@10 medio de la red (0,0040) queda por debajo del
aleatorio (0,0053) y dentro de su rango (0,0012–0,0135). Popularidad y Contenido son deterministas
salvo por el desempate, y su variación entre semillas es nula.

**Tabla 20.** NDCG@10 en prueba sobre 30 semillas, presupuesto de búsqueda y complejidad.

| Modelo | Media | Desv. | Mín. | Máx. | Usuarios nuevos (media) | Parámetros entrenables | Configuraciones | Tiempo de búsqueda |
|---|---|---|---|---|---|---|---|---|
| Aleatorio | 0,0053 | 0,0030 | 0,0012 | 0,0135 | 0,0066 | 0 | 1 | 0 s |
| Popularidad | 0,0038 | 0,0000 | 0,0038 | 0,0038 | 0,0038 | 0 | 1 | 0 s |
| Contenido (preferencias) | 0,0024 | 0,0000 | 0,0024 | 0,0024 | 0,0077 | 0 | 1 | 0 s |
| ItemKNN | 0,0043 | 0,0025 | 0,0006 | 0,0111 | 0,0038 | 0 (guarda una matriz de similitud de 1.000 × 1.000) | 8 | 0,3 s |
| iALS | 0,0032 | 0,0016 | 0,0006 | 0,0068 | 0,0038 | 16.000 | 36 | 14 s |
| Dos torres (red) | 0,0040 | 0,0022 | 0,0000 | 0,0088 | 0,0074 | 23.104 | 30 | 15 s |

*Fuente:* elaboración propia. ItemKNN e iALS no tienen variables de contenido; para usuarios nuevos
recurren a la popularidad.

![Figura 43]({{ '/assets/m3/m3_comparacion_semillas.png' | relative_url }})

*Figura 43.* NDCG@10 en prueba de cada modelo sobre 30 semillas, para usuarios conocidos y nuevos.
La línea discontinua es la media del recomendador aleatorio. *Fuente:* elaboración propia.

**Prueba pareada.** Por usuario, la red y cada referencia solo difieren en 9 a 11 de los 525
usuarios de prueba (`comparar.py`). La diferencia media de NDCG@10 entre la red y cada referencia
tiene un IC 95 % que contiene el 0 en todos los casos (por ejemplo, red − popularidad: 0,000
[−0,004; 0,004]; Wilcoxon $$p = 0{,}93$$). Una prueba de Mann-Whitney entre las 30 semillas daría
"significativa" la ventaja de la red sobre la regla de contenido ($$p < 10^{-6}$$). Pero esa prueba
compara la variación entre semillas con un modelo que no tiene ninguna, y no la variación entre
usuarios, que es la que importa. Es un ejemplo de por qué la unidad de comparación debe ser el
usuario.

![Figura 44]({{ '/assets/m3/m3_metricas_vs_k.png' | relative_url }})

*Figura 44.* Precision, Recall y NDCG en prueba en función de K para cada modelo. *Fuente:*
elaboración propia.

**Cobertura y concentración.** Aquí sí hay diferencias claras, aunque no de acierto (Figura 45).
El aleatorio e ItemKNN recomiendan casi todo el catálogo. Con relaciones tan escasas, la similitud
de ItemKNN es casi siempre 0 y el desempate aleatorio decide la lista. Popularidad recomienda los
mismos 11 destinos a todos (cobertura 1,1 %, Gini 0,99). La red cubre el 14,9 % del catálogo con
Gini 0,92: recomienda casi lo mismo a todos los usuarios.

![Figura 45]({{ '/assets/m3/m3_cobertura_concentracion.png' | relative_url }})

*Figura 45.* Cobertura del catálogo en función de K, exposición acumulada según la popularidad del
destino en entrenamiento y curva de Lorenz de las exposiciones en las listas top-10. *Fuente:*
elaboración propia.

**Usuarios con pocas y muchas interacciones.** La red obtiene NDCG@10 de 0,0100 con los 112
usuarios con muchas interacciones y de 0,0022 con los 413 con pocas (Figura 46). Pero el IC 95 % del
grupo "muchas" va de 0 a 0,022 y contiene al aleatorio (0,0032). Con 112 usuarios y uno o dos
aciertos, la diferencia no es distinguible del azar. Ningún modelo tiene un desempeño
significativamente distinto entre los dos grupos.

![Figura 46]({{ '/assets/m3/m3_pocas_muchas.png' | relative_url }})

*Figura 46.* NDCG@10 en prueba para usuarios con pocas (1) y muchas (2 o más) interacciones de
entrenamiento, con IC 95 % por *bootstrap*. *Fuente:* elaboración propia.

**Recomendaciones para 5 usuarios con perfiles distintos.** Se eligió un usuario de cada grupo de
preferencias (el más activo de cada uno), un usuario con acierto y uno con una sola interacción
(Tabla 21; `evaluacion/usuarios_ejemplo.csv`).

**Tabla 21.** Recomendaciones de la red para 5 usuarios de prueba.

| Usuario | Preferencias | Historial (entrenamiento) | Destino de prueba | Top-10 de la red | ¿Acierto? |
|---|---|---|---|---|---|
| 454 | Beaches, Historical | Kerala (5), Jaipur (5), Jaipur (3), Goa (2), Leh (5) | Leh Ladakh | 10 ids de Leh Ladakh | No |
| 234 | City, Historical | Goa (1), Kerala (2), Leh (5), Goa (2), Leh (3) | Taj Mahal | 10 ids de Leh Ladakh | No |
| 20 | Nature, Adventure | Jaipur (2), Kerala (4), Taj (3), Taj (5), Kerala (4) | Kerala Backwaters | 10 ids de Leh Ladakh | No |
| 69 | City, Historical | Kerala (1) | Leh Ladakh (id 170) | 10 ids de Leh Ladakh, entre ellos el 170 | Sí |
| 1 | Beaches, Historical | Goa (3) | Taj Mahal | 10 ids de Leh Ladakh | No |

*Fuente:* elaboración propia. Entre paréntesis, la calificación de cada visita o reseña.

**¿Tienen sentido?** No. La red recomienda los mismos ids de Leh Ladakh, con `Popularity` baja
(7,5–8,1), a usuarios con perfiles opuestos. El usuario 454 prefiere playas y sitios históricos;
el 20, naturaleza y aventura. El único acierto (usuario 69) coincide con la tasa esperada al azar:
el 1,1 % de 525 usuarios son 6. Una recomendación sensata para el usuario 1 serían playas de Goa o
el Taj Mahal, que es lo que hace la regla de contenido.

El colapso es coherente con la falta de señal (Tabla 18): sin nada que aprender, la red converge
a una lista casi fija. No se encontró por qué prefiere ids de Leh Ladakh con `Popularity` baja. Se
probó una hipótesis: que la pérdida *softmax* en el lote, que penaliza de más a los destinos
frecuentes (Yi et al., 2019), empujara la lista hacia destinos nunca vistos en entrenamiento. Los
datos no la apoyan: el 38 % de los destinos recomendados nunca se vio en entrenamiento, casi lo
mismo que en el catálogo (39 %).

**Proyección de los *embeddings*.** La salida de la torre de destino forma 5 grupos limpios, uno
por tipo (silueta 0,60 con t-SNE y 0,67 con UMAP; Figura 47). Pero los grupos no los aprendió la
red de los usuarios: el tipo entra como variable de contenido, y como cada tipo es un solo lugar,
los 200 destinos de un tipo comparten todas las variables menos `Popularity`. Dentro de cada grupo,
el orden sigue a `Popularity`. El *embedding* de id, que es la parte aprendida de las
interacciones, no tiene ninguna estructura (silueta −0,02): las interacciones no enseñaron nada que
agrupe a los destinos.

![Figura 47]({{ '/assets/m3/m3_embeddings.png' | relative_url }})

*Figura 47.* Proyección en dos dimensiones de los destinos con t-SNE (van der Maaten y Hinton,
2008) y UMAP (McInnes et al., 2018): salida de la torre de destino y solo el *embedding* de id,
coloreados por tipo. Se indica el coeficiente de silueta (Rousseeuw, 1987) respecto al tipo.
*Fuente:* elaboración propia.

**Control positivo: ¿el código detecta señal cuando la hay?** Un resultado nulo puede deberse a los
datos o a un error de código (una fuga, una máscara mal aplicada, una métrica mal calculada). Para
distinguirlo, se generaron interacciones sintéticas **con** señal conocida y se corrió el mismo
flujo (`control_positivo.py`). Se conservaron los mismos usuarios, el mismo catálogo y el mismo
número de interacciones por usuario. Cada interacción es de un tipo preferido con probabilidad 0,8,
y dentro del tipo el destino se elige con peso $$e^{2 z(\text{Popularity})}$$.

Con esos datos los modelos se separan claramente del azar (Figura 48). Con 10 semillas, el NDCG@10
pasa a:
- 0,054 la regla de contenido;
- 0,029 la popularidad;
- 0,026 iALS;
- 0,019 la red;
- 0,004 el aleatorio.

Con usuarios nuevos, la regla de contenido llega a 0,093 y la red a 0,028. Esto descarta un error
de código. También muestra que, aun con señal, la red no supera a una regla que coincide con el
mecanismo que generó los datos, y que su variabilidad entre semillas es alta (desviación 0,014).

![Figura 48]({{ '/assets/m3/m3_control_positivo.png' | relative_url }})

*Figura 48.* NDCG@10 en prueba (media ± desviación, 10 semillas) con los datos reales y con datos
sintéticos con señal conocida, para usuarios conocidos y nuevos. *Fuente:* elaboración propia.

**Sensibilidad al nivel del ítem.** Como los 1.000 destinos son 5 lugares, se repitió todo el flujo
recomendando lugares ($$K = 1$$; `--set data.nivel_item=lugar`). El acierto al azar es mucho más
alto, porque el usuario elige entre unos 3 lugares que aún no visitó. Las conclusiones no cambian:
el Hit@1 de la red (0,326 ± 0,032 en 30 semillas) está dentro del rango del aleatorio (0,305 ±
0,020; mínimo 0,257, máximo 0,346), y la prueba pareada contra la popularidad tiene un IC 95 % de
[−0,048; 0,067]. Las figuras de este análisis están en `outputs/nivel_lugar/figures/`.

## 5.9 Preguntas de negocio

**1. Usuarios nuevos.** Se compararon cuatro estrategias sobre los 129 usuarios apartados por
completo, de los que solo se conoce el perfil (Tabla 22, Figura 49).

**Tabla 22.** Estrategias para usuarios sin historial (NDCG@10 y Recall@10 en prueba, 30 semillas).

| Estrategia | NDCG@10 (media ± desv.) | Recall@10 | Cobertura@10 |
|---|---|---|---|
| Aleatorio | 0,0066 ± 0,0046 | 0,011 | 73 % |
| Popularidad | 0,0038 ± 0 | 0,007 | 1 % |
| Contenido (preferencias declaradas) | 0,0077 ± 0 | 0,011 | 2,5 % |
| Dos torres con id desconocido | 0,0074 ± 0,0043 | 0,012 | 14 % |

*Fuente:* elaboración propia.

En estos datos, ninguna estrategia supera al azar. La recomendación para la empresa es usar la
**regla por preferencias declaradas**:
- empata con la red en desempeño;
- no requiere entrenamiento;
- se puede explicar al cliente ("porque te gustan las playas");
- es la que mejor funciona cuando hay señal (control positivo: 0,093 frente a 0,028 de la red).

Al registrarse, el cliente debería elegir sus preferencias de una lista. Es la misma lista que usa
la aplicación web.

![Figura 49]({{ '/assets/m3/m3_usuarios_nuevos.png' | relative_url }})

*Figura 49.* NDCG@10 de cada estrategia para usuarios nuevos sobre 30 semillas. *Fuente:*
elaboración propia.

**2. Concentración de la demanda.** Si cada uno de los 525 usuarios de prueba reservara su primera
recomendación (Figura 50):
- **Popularidad** enviaría a todos al Taj Mahal: el 100 % de las primeras recomendaciones y el
  49,6 % del top-10 (HHI 0,34).
- **La red** también concentra (HHI 0,33). Reparte el top-10 entre Leh Ladakh (38 %), Taj Mahal
  (34 %) y Kerala (27 %), y casi no recomienda Goa (0 %) ni Jaipur (1 %).
- **El aleatorio, ItemKNN e iALS** reparten cerca de un 20 % por lugar (HHI 0,20–0,21), parecido a
  la demanda real de prueba (16–22 % por lugar).

Con un cupo supuesto de 120 viajeros por lugar al mes (`negocio.cupos_por_lugar`), la red
excedería el cupo de Leh Ladakh (200 viajeros), Taj Mahal (177) y Kerala (140), y dejaría vacíos
Goa y Jaipur. La popularidad excedería el cupo del Taj Mahal más de 4 veces. Para la empresa, eso
significa buses llenos hacia unos destinos y sillas vacías hacia otros. Y la concentración la
produce el modelo, no la demanda de los clientes. Si se usara un recomendador así, convendría
limitar la exposición por lugar a su capacidad y mezclar las listas con diversidad.

![Figura 50]({{ '/assets/m3/m3_concentracion_lugares.png' | relative_url }})

*Figura 50.* Reparto de las recomendaciones top-10 por lugar y usuarios que irían a cada lugar si
reservaran la primera recomendación, frente a un cupo supuesto de 120. *Fuente:* elaboración propia.

**3. Campaña de un solo destino.**

*Supuestos.*
- Se promociona un lugar a 300 usuarios.
- La conversión es que el siguiente destino del usuario (el de prueba) sea ese lugar.
- El 5 % de las conversiones se vuelve un viaje comprado (`negocio.tasa_clic_a_viaje`; es un
  supuesto, no un dato).
- Solo son elegibles los usuarios que aún no han interactuado con el lugar.

*Estrategias comparadas.*
- los 300 usuarios con mayor puntaje de la red para ese lugar;
- el grupo de preferencias con más afinidad histórica por el lugar;
- 300 usuarios al azar (Tabla 23, Figura 51).

**Tabla 23.** Tasa de conversión esperada por lugar y estrategia (IC 95 %), con 300 usuarios.

| Lugar | Red (top-300) | Segmento con más afinidad | Al azar | Conversiones esperadas (red) | Viajes esperados (red) |
|---|---|---|---|---|---|
| Goa Beaches | 23,0 % [18,3; 28,0] | 21,1 % (Beaches, Historical) | 20,3 % | 69 | 3,5 |
| Jaipur City | 12,7 % [9,0; 16,3] | 14,9 % (City, Historical) | 14,3 % | 38 | 1,9 |
| Kerala Backwaters | 22,3 % [17,7; 27,0] | 26,4 % (Nature, Adventure) | 22,7 % | 67 | 3,4 |
| Leh Ladakh | 22,7 % [18,0; 27,3] | 24,5 % (Nature, Adventure) | 23,0 % | 68 | 3,4 |
| Taj Mahal | 21,0 % [16,3; 25,7] | 23,2 % (Beaches, Historical) | 19,0 % | 63 | 3,2 |

*Fuente:* elaboración propia. Los segmentos tienen entre 106 y 123 usuarios elegibles, no 300.

Ninguna estrategia de segmentación se distingue del azar: todos los intervalos se solapan. Si la
empresa tuviera que promocionar un solo lugar este mes, el modelo no ayuda a elegir. Lo mostraría
a todos los usuarios elegibles y elegiría el lugar por margen, capacidad y temporada. Por la
temporada, Leh Ladakh (abril–junio) o Kerala (septiembre–marzo), según el mes. Esperaría unas 60–70
conversiones y 3–4 viajes por cada 300 usuarios, igual que con una selección al azar.

En una primera versión, la red sí parecía ganar a nivel de lugar (33 % frente a 22 % al azar). Era
un artefacto: la red no podía elegir a usuarios que ya habían visitado el lugar, porque esos
destinos están excluidos de su lista, y el azar sí los elegía. Esos usuarios no pueden convertir.
Al restringir todas las estrategias al mismo grupo elegible, la ventaja desapareció (sección 8).

![Figura 51]({{ '/assets/m3/m3_campana.png' | relative_url }})

*Figura 51.* Tasa de conversión de la campaña por lugar y estrategia, con IC 95 % por *bootstrap*.
*Fuente:* elaboración propia.

## 5.10 Discusión y aprendizajes

- **Qué aportó la red.** Nada medible en acierto: el NDCG@10 de la red (0,0040 ± 0,0022 en 30
  semillas) es indistinguible del aleatorio y de las referencias. Tiene 23.104 parámetros, frente a 0
  de la popularidad y la regla de contenido, y es menos interpretable que ambas. Además concentra
  las recomendaciones en pocos lugares, lo que es un riesgo operativo. En este problema, la red **no
  justifica su complejidad**. No es un caso aislado: en una revisión sistemática de métodos
  neuronales de recomendación, la mayoría de los que se pudieron reproducir fueron superados por
  métodos simples bien ajustados (Ferrari Dacrema et al., 2019).
- **El techo lo pone el dato, no el modelo.** Las pruebas de hipótesis de la sección 5.3 ya
  anticipaban el resultado antes de entrenar: si un usuario no repite gustos (H6) y la calificación
  no depende de nada (H2–H5), ningún modelo puede superar al azar. Conviene probar si hay señal
  antes de buscar arquitecturas.
- **Un resultado nulo necesita un control positivo.** Sin él no se puede saber si "no aprende"
  significa "no hay nada que aprender" o "el código está mal". El control positivo muestra las dos
  cosas a la vez: el código funciona, y la red no es la mejor opción ni siquiera con señal.
- **La búsqueda de hiperparámetros con validación ruidosa elige por suerte.** La mejor configuración
  tuvo NDCG de validación 0,0079 y en prueba volvió al nivel del azar. Con 280 usuarios de
  validación, la diferencia entre configuraciones es ruido.
- **La unidad de comparación es el usuario, no la semilla.** Una prueba entre semillas declaró
  "significativa" una diferencia que, por usuario, involucra solo a 9 personas de 525 y tiene un
  intervalo que contiene el 0.
- **Los detalles de evaluación pueden fabricar ventajas.** Dos errores de este tipo aparecieron en
  el trabajo: los empates sin desempate aleatorio y la campaña con grupos elegibles distintos. Los
  dos daban ventajas a un modelo sin que aprendiera nada.
- **Cobertura y concentración importan aunque el acierto sea igual.** Con el mismo Recall, la
  popularidad y la red concentrarían la demanda en uno a tres lugares. ItemKNN e iALS la reparten
  como la demanda real.
- **Con datos reales, el siguiente paso** es recoger interacciones de clientes de la empresa,
  comprobar primero H1 y H6 con ellos y solo entonces comparar modelos. La regla por preferencias es
  un buen punto de partida mientras tanto.

# 6. Ética

Para el Módulo 1: los datos son agregados por terminal y no contienen información personal. El
riesgo principal es dimensionar con datos incompletos y dejar pasajeros sin servicio en zonas con
terminales que reportan mal. La plantilla de conductores depende de límites legales de jornada
(sección 3.9). Si se fija por debajo, presiona a los conductores a trabajar de más, con riesgo para
la seguridad vial.

Para el Módulo 2:
- **Privacidad de los conductores.** Una cámara de cabina graba la cara y el comportamiento del
  conductor durante toda la jornada. Debe haber consentimiento informado y una política escrita de
  qué se guarda. Basta con el cuadro del evento y no con video continuo. Hay que definir por cuánto
  tiempo se guarda y quién lo ve: el coordinador de seguridad vial, no otras áreas. El conjunto
  usado declara consentimiento de los participantes (Afridi et al., 2025).
- **Uso de las alertas.** Las alertas deben servir para formación y no como prueba automática para
  sancionar. El modelo se equivoca en cerca de 1 de cada 10 imágenes (sección 4.8), y una sanción
  basada en un falso positivo es injusta.
- **Sesgos.** Las imágenes son de Bangladés, con otros vehículos, posiciones de la cámara,
  vestimenta y condiciones de luz. El desempeño en conductores colombianos no está medido, y el
  desempeño por fuente (sección 4.8) ya muestra que cambia con el tipo de imagen. Antes de usarlo,
  habría que validar con imágenes propias de la flota y revisar si el error cambia con el tono de
  piel, el uso de gafas o el turno nocturno.

Para el Módulo 3:
- **Datos personales.** El conjunto trae nombre y correo de cada usuario. Aunque son sintéticos
  (20 nombres repetidos con correos `@example.com`), los datos procesados del repositorio los
  eliminan. El modelo no los necesita: usa solo el id, las preferencias, el género y el tamaño del
  grupo. Con clientes reales, el historial de viajes revela dónde está o estará una persona.
  Debe guardarse seudonimizado, con consentimiento explícito para usarlo en recomendaciones, y el
  cliente debe poder borrarlo.
- **Sesgos.** El género entra como variable del perfil. En estos datos no influye (H5b), pero con
  datos reales podría hacer que el sistema recomiende destinos distintos a hombres y mujeres con
  las mismas preferencias. Antes de usarlo habría que medir esa diferencia o quitar la variable.
  Los datos sintéticos además no representan a los clientes colombianos de la empresa.
- **Riesgos del sistema.** Un recomendador que concentra la demanda (sección 5.9) llena unos
  destinos y vacía otros, con efectos sobre la capacidad de la operación y sobre los operadores
  aliados. Presentar como "personalizada" una recomendación que en realidad es casi aleatoria
  también es engañoso para el cliente. Mientras no haya evidencia de señal, el canal debería
  presentar las sugerencias como "destinos destacados" y no como "elegidos para ti".

# 7. Uso de inteligencia artificial

Se usó un asistente de IA (Claude) en los tres módulos y en el reporte. Se transcriben los
prompts principales de cada etapa y lo que produjo cada uno.

**Módulo 1.**
- Prompt de código base, con una muestra de 1.000 registros adjunta: "Usa los 1000 datos adjuntados para crear el codigo base del modulo 1, ignora la ruta, luego de descargar el conjunto de datos lo cambio". El asistente generó
  el módulo 1 completo (preparación, modelos de referencia, redes, búsqueda, evaluación y
  preguntas de negocio). Al tener el conjunto descargado, el equipo cambió la ruta de los datos en
  `config.yaml`.
- Prompt de descarga: "Crea el codigo para descargar los datos desde la api, considera que son casi 50 millones de filas". El primer script intentaba bajar el conjunto completo y hubo que
  rehacerlo por bloques y solo con las rutas más usadas (hallazgo M1-1).

**Módulo 2.**
- Prompt de código base: "Asume la ruta data/Multi-Class Driver Behavior Image Dataset, crea el codigo base para el modulo 2". El asistente generó todos los archivos del módulo, excepto
  `fuga.py` y `preprocesar.py`, que escribió el equipo. La primera partición dejaba los grupos
  encadenados y la prueba casi vacía (hallazgo M2-2).

**Reporte de los módulos 1 y 2.**
- Prompt: "Crea la estructura del informe con referencias, formulas y todo lo que no requiera interpretacion y analisis". El asistente generó la estructura de las secciones 2 a 4, las fórmulas y las
  referencias, y dejó como pendientes las partes de interpretación y análisis. Esas partes (contraste
  de hipótesis, lectura de figuras, respuestas a las preguntas de negocio y discusión) las escribió
  el equipo a partir de los resultados.

**Módulo 3 y cierre.**

El módulo 3 se construyó con un asistente de IA (Claude) a partir de este prompt: "Tengo
que hacer el módulo 3 para este trabajo Ayudame", con el enunciado en PDF y el repositorio del
equipo. El asistente generó el código, las figuras y el borrador de la sección 5. El equipo debe
revisar y poder explicar cada parte. Dos errores del código generado se detectaron y corrigieron
durante el trabajo (sección 8).

Después, con el prompt "termina todo" y luego "y subelo", el asistente hizo cuatro cosas:
- construyó la aplicación web (`app/`);
- reentrenó en CPU los modelos finales de los módulos 1 y 2, que no estaban en el repositorio;
- generó la figura de arquitectura del módulo 1;
- completó las fuentes pendientes del reporte (DIVIPOLA, paro nacional, normativa de jornada y
  artículo del conjunto del módulo 2).

Antes de buscar cada fuente, el asistente escribió lo que "recordaba". Así, las diferencias con la
fuente quedaron como evidencia para la sección 8.

**Impacto.** La IA aceleró la escritura de código y de texto: el código base de los tres módulos y la
estructura del reporte salieron en pocas sesiones. Pero sus errores no se anuncian. En los módulos 1
y 2 el código generado funcionaba con una muestra pequeña y falló con los datos reales: la descarga
no escalaba a 49 millones de filas y la partición no repartía las imágenes. En el módulo 3, dos
errores produjeron ventajas falsas sin que nada fallara. Por eso cada resultado
sorprendente se verificó con un experimento: el control positivo, el clon limpio y la repetición
del flujo completo.

# 8. Cacería de la alucinación

Se documentan seis hallazgos, al menos uno por módulo, en cuatro categorías:
- **Módulo 1:** M1-1 (código y datos del mundo real: descarga desde la API).
- **Módulo 2:** M2-1 (bibliografía) y M2-2 (código: partición con fuga de información).
- **Módulo 3:** M3-1, M3-2 y M3-3 (código y estadística).

**Hallazgo M3-1 (código: comparación con grupos distintos en la campaña).**
1. *Prompt:* "Tengo que hacer el módulo 3 para este trabajo Ayudame" (con el enunciado en PDF).
2. *Respuesta de la IA:* la función `campana()` de `models/modulo3/negocio.py` comparaba los 300
   usuarios con mayor puntaje de la red contra 300 usuarios al azar tomados de **todos** los
   usuarios de prueba.
3. *Sospecha:* a nivel de lugar, la red convertía el 33 % frente al 22 % del azar en Leh Ladakh,
   con intervalos que no se solapaban. Eso contradecía H6 (sin señal) y el resto de la evaluación,
   donde la red no supera al azar.
4. *Evidencia:* el puntaje de la red excluye los destinos que el usuario ya tiene, así que la red
   nunca elegía a quien ya había visitado el lugar. Esos usuarios no pueden convertir, porque su
   destino de prueba siempre es otro lugar. El azar sí los incluía. Al restringir las tres
   estrategias a los mismos usuarios elegibles, la red y el azar convierten igual (33,3 % y 33,3 %
   en Leh Ladakh).
5. *Corrección:* todas las estrategias eligen dentro del mismo grupo elegible (usuarios sin
   interacción con el lugar).
6. *Lección:* toda comparación debe hacerse sobre el mismo conjunto de candidatos. Una ventaja
   grande donde las pruebas de la sección 5.3 dicen que no hay señal es motivo para revisar el
   código antes de reportarla.

**Hallazgo M3-2 (código y estadística: prueba degenerada a nivel de lugar).**
1. *Prompt:* el mismo del hallazgo M3-1.
2. *Respuesta de la IA:* la prueba de permutación de H6 se calculaba sobre las interacciones ya
   agregadas al nivel del ítem configurado.
3. *Sospecha:* a nivel de lugar, H6 daba $$p = 1{,}000$$ exacto.
4. *Evidencia:* al agregar por lugar, dos visitas de un usuario al mismo lugar se funden en una
   sola interacción. Entonces ningún usuario tiene dos interacciones del mismo tipo (cada tipo es un
   solo lugar), el estadístico observado vale 0 por construcción y ninguna permutación puede ser
   menor. Calculada sobre los `DestinationID`, la prueba da $$p = 0{,}376$$.
5. *Corrección:* H6 se calcula siempre sobre los `DestinationID` originales.
6. *Lección:* un valor $$p$$ exactamente 0 o 1 casi siempre indica una prueba mal planteada.
   Conviene calcular a mano el valor del estadístico en un caso pequeño.

**Hallazgo M3-3 (código: tipo de dato perdido al guardar la configuración).**
1. *Prompt:* el mismo del hallazgo M3-1.
2. *Respuesta de la IA:* `busqueda.py` escribía `mejor_config.yaml` releyendo los hiperparámetros
   desde el texto del CSV de resultados.
3. *Sospecha:* al cambiar el optimizador a AdamW, el entrenamiento final falló con un `TypeError`
   en el optimizador.
4. *Evidencia:* PyYAML interpreta el texto `1e-05` como cadena y no como número (le falta el punto
   decimal), así que `weight_decay` llegaba como `'1e-05'`.
5. *Corrección:* se guardan los valores originales de cada configuración, y el entrenamiento
   convierte a número la tasa de aprendizaje y el decaimiento.
6. *Lección:* no hay que reconstruir valores a partir de su representación en texto. Una prueba que
   cargue la configuración guardada y entrene una época lo habría detectado.

**Hallazgo M2-1 (bibliografía: año del artículo del conjunto).**
1. *Prompt:* "termina todo" (con el reporte, que pedía completar la referencia del artículo).
2. *Respuesta de la IA:* antes de buscar, el asistente afirmó: "Hay un artículo en *Data in Brief*
   de 2024 que describe el dataset del Módulo 2".
3. *Sospecha:* el conjunto se publicó en Mendeley Data en noviembre de 2024, y un artículo de
   *Data in Brief* suele salir meses después. Además, la referencia que el equipo había dejado en
   el reporte ya tenía un DOI con "2025" (`10.1016/j.dib.2025.111529`).
4. *Evidencia:* el registro del artículo en PubMed Central indica *Data in Brief*, volumen 60,
   artículo 111529, publicado en abril de 2025 (DOI 10.1016/j.dib.2025.111529).
5. *Corrección:* el conjunto se cita como Afridi et al. (2024) y el artículo como Afridi et al.
   (2025), con dos entradas distintas en las referencias.
6. *Lección:* el año de un conjunto de datos y el de su artículo pueden diferir. Hay que tomar el
   año del registro del DOI, no de la memoria.

**Hallazgo M1-1 (código y datos del mundo real: descarga del conjunto completo desde la API).**
1. *Prompt:* "Crea el codigo para descargar los datos desde la api, considera que son casi 50 millones de filas".
2. *Respuesta de la IA:* el primer script intentaba descargar el conjunto completo de una sola vez
   desde la API de datos.gov.co (`/resource/eh75-8ah6`), sin filtrar por rutas ni partir la
   consulta por fechas.
3. *Sospecha:* la descarga no terminaba: las peticiones agotaban el tiempo de espera del servidor y
   había que empezar de nuevo.
4. *Evidencia:* el conjunto tiene unos 49,2 millones de registros desde el 1 de enero de 2021
   (sección 3.2). Una consulta de ese tamaño no responde dentro del tiempo de espera del servidor.
   Además, sin parámetros de paginación, la API SODA devuelve solo las primeras 1.000 filas, así que
   una descarga "completa" sin paginar tampoco habría traído el conjunto.
5. *Corrección:* `descargar_datos.py` se rehízo en tres pasos. Primero ordena las rutas por pasajeros
   con una agregación en el servidor (`ranking`). Después descarga los registros crudos solo de las
   rutas más usadas y de su regreso (`rutas --top 6`). Cada consulta se parte en bloques de 31 días y
   se pagina; cada bloque terminado se guarda en caché, y un bloque que no responde se divide en
   mitades. Así se descargaron 3.021.939 registros en lugar de 49 millones (Tabla 2).
6. *Lección:* antes de descargar, hay que preguntar al servidor cuántas filas cumplen el filtro (el
   script ya lo permite con `--solo-conteo`) y leer cómo pagina la API. Una prueba con un bloque de
   7 días habría mostrado el problema antes de lanzar la descarga completa.

**Hallazgo M2-2 (código: particiones incompletas por grupos encadenados).**
1. *Prompt:* "Asume la ruta data/Multi-Class Driver Behavior Image Dataset, crea el codigo base para el modulo 2".
2. *Respuesta de la IA:* la primera versión de `particion.py` unía como duplicadas las imágenes con
   distancia de Hamming de hasta 6 o similitud coseno de al menos 0,95, y enviaba cada grupo completo
   a una sola partición.
3. *Sospecha:* las particiones salían incompletas: casi todas las imágenes caían en un mismo grupo,
   y la partición de prueba quedaba con una sola imagen.
4. *Evidencia:* la unión de duplicados es transitiva: si A se parece a B y B a C, A, B y C quedan en
   el mismo grupo aunque A y C no se parezcan. Con cuadros consecutivos de una misma sesión, esa
   cadena unió el conjunto en 3 componentes gigantes (sección 4.4). Como un grupo no se puede partir,
   el reparto 70/15/15 era imposible.
5. *Corrección:* umbrales estrictos (Hamming ≤ 2 y coseno ≥ 0,985) solo para duplicados, y las
   sesiones se aproximan aparte con el método de Ward en 150 grupos (el mayor tiene 258 imágenes).
   El reparto se elige entre 200 intentos, el código avisa si el grupo más grande supera el tamaño
   de la prueba, y la verificación compara cada imagen de validación y prueba con su vecino más
   cercano en entrenamiento.
6. *Lección:* antes de entrenar hay que revisar el tamaño de los grupos y el conteo de imágenes por
   clase y partición. Una partición "sin fuga" que deja la prueba casi vacía no sirve, aunque no
   tenga fuga.

**Otras verificaciones sin hallazgo (módulo 1).** Antes de buscar, el asistente también anotó estas
afirmaciones, y las fuentes las confirmaron:
- `47570` es Puebloviejo (Magdalena) (DANE, s. f.-b).
- La Ley 2101 de 2021 lleva la jornada a 42 horas en julio de 2026 (Congreso de la República de
  Colombia, 2021).
- El modelo MLP del módulo 1, reentrenado en CPU con la misma configuración y semilla, obtiene MASE
  de prueba de 0,868, frente a 0,889 en la GPU del equipo. La diferencia viene de que las
  operaciones en GPU no son deterministas, y queda dentro del rango de las 30 semillas (0,841–0,923).
  No es un error, pero muestra que "misma semilla" no garantiza el mismo número en otro hardware.
  Lo mismo pasa con el ajuste fino del módulo 2: reentrenado en CPU obtiene F1 macro de prueba de
  0,881, frente a 0,898 del modelo original, dentro del rango de sus 30 semillas (0,847–0,901).

# Referencias

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image
Dataset* (Versión 1) [Conjunto de datos]. Mendeley Data.
https://doi.org/10.17632/mzb4b6dff3.1

Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset
for real-time detection and road safety enhancement. *Data in Brief, 60*, Artículo 111529.
https://doi.org/10.1016/j.dib.2025.111529

Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). *MSTL: A seasonal-trend decomposition
algorithm for time series with multiple seasonal patterns* (arXiv:2107.13462). arXiv.
https://doi.org/10.48550/arXiv.2107.13462

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of
Machine Learning Research, 13*, 281–305.

Botero, F. (2021). *Paro nacional en Colombia: Cuando la movilización social alimenta los intereses
criminales*. Global Initiative Against Transnational Organized Crime.
https://globalinitiative.net/analysis/colombia-national-strike/

Cameron, A. C., & Trivedi, P. K. (2013). *Regression analysis of count data* (2.ª ed.). Cambridge
University Press.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y.
(2014). Learning phrase representations using RNN encoder–decoder for statistical machine
translation. En *Proceedings of the 2014 Conference on Empirical Methods in Natural Language
Processing* (pp. 1724–1734). https://doi.org/10.3115/v1/D14-1179

Congreso de la República de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso
remunerado de algunos días festivos*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Congreso de la República de Colombia. (2021). *Ley 2101 de 2021, por medio de la cual se reduce
la jornada laboral semanal de manera gradual, sin disminuir el salario de los trabajadores y se
dictan otras disposiciones*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506

Corte Suprema de Justicia, Sala de Casación Laboral. (2004, 4 de agosto). *Sentencia con radicación
22189* (C. Tarquino Gallego, M. P.). https://normativa.colpensiones.gov.co/colpens/docs/csj_scl_22189_2004.htm

Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. En
*Proceedings of the 10th ACM Conference on Recommender Systems* (pp. 191–198).
https://doi.org/10.1145/2959100.2959190

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale
hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition*
(pp. 248–255). https://doi.org/10.1109/CVPR.2009.5206848

Departamento Administrativo Nacional de Estadística. (s. f.-a). *División Político-Administrativa
de Colombia (DIVIPOLA)*. Recuperado el 2 de diciembre de 2026, de
https://www.dane.gov.co/index.php/component/content/article/488-division-polistico-administrativa?Itemid=5039&catid=72

Departamento Administrativo Nacional de Estadística. (s. f.-b). *Censo Nacional de Población y
Vivienda 2018: Ficha del departamento de Magdalena (47)*. Recuperado el 2 de diciembre de 2026, de
https://sitios.dane.gov.co/cnpv/app/views/informacion/fichas/47.pdf

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
Economic Statistics, 13*(3), 253–263.

Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making much progress? A
worrying analysis of recent neural recommendation approaches. En *Proceedings of the 13th ACM
Conference on Recommender Systems* (pp. 101–109). https://doi.org/10.1145/3298689.3347058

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

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. En
*2008 Eighth IEEE International Conference on Data Mining* (pp. 263–272).
https://doi.org/10.1109/ICDM.2008.22

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy.
*International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by
reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine
Learning* (pp. 448–456). PMLR.

Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM
Transactions on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *International
Conference on Learning Representations*.

Koenker, R., & Bassett, G., Jr. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50.
https://doi.org/10.2307/1913643

Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. En
*International Conference on Learning Representations*.

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *International
Conference on Learning Representations*.

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning
Research, 9*(86), 2579–2605.

McCulloch, W. S., & Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity.
*Bulletin of Mathematical Biophysics, 5*(4), 115–133. https://doi.org/10.1007/BF02478259

McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform manifold approximation and projection
for dimension reduction* (arXiv:1802.03426). arXiv. https://doi.org/10.48550/arXiv.1802.03426

Mehra, A. (s. f.). *Travel Recommendation Dataset (India Travel Recommender System Dataset)*
[Conjunto de datos]. Kaggle. Recuperado el 1 de diciembre de 2026, de
https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. En
*Proceedings of the 27th International Conference on Machine Learning* (pp. 807–814).

Prechelt, L. (1998). Early stopping — but when? En G. B. Orr & K.-R. Müller (Eds.), *Neural
networks: Tricks of the trade* (pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3

Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian personalized
ranking from implicit feedback. En *Proceedings of the 25th Conference on Uncertainty in Artificial
Intelligence* (pp. 452–461). AUAI Press.

Rendle, S., Krichene, W., Zhang, L., & Anderson, J. (2020). Neural collaborative filtering vs. matrix
factorization revisited. En *Proceedings of the 14th ACM Conference on Recommender Systems* (pp.
240–248). https://doi.org/10.1145/3383313.3412488

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster
analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.
https://doi.org/10.1016/0377-0427(87)90125-7

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by
back-propagating errors. *Nature, 323*(6088), 533–536. https://doi.org/10.1038/323533a0

Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic
forecasting with autoregressive recurrent networks. *International Journal of Forecasting,
36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001

Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering
recommendation algorithms. En *Proceedings of the 10th International Conference on World Wide Web*
(pp. 285–295). https://doi.org/10.1145/371920.372071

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

Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., Zhao, Z., Wei, L., & Chi, E.
(2019). Sampling-bias-corrected neural modeling for large corpus item recommendations. En
*Proceedings of the 13th ACM Conference on Recommender Systems* (pp. 269–277).
https://doi.org/10.1145/3298689.3346996

Yu, K., & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters,
54*(4), 437–447.

Zauner, C. (2010). *Implementation and benchmarking of perceptual image hash functions* [Tesis de
maestría, Upper Austria University of Applied Sciences].
