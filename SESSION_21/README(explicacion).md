# Session 21 — Calibración geométrica, calibración radiométrica y detección de costa

Este README explica cómo reproducir el trabajo de la Session 21, qué hace cada script, qué archivos genera y cómo explicar la metodología al resto del grupo.

> **Resumen del estado:** se han procesado las escenas Sentinel-2 del 27 de noviembre de 2026 y se han generado los cuatro casos pedidos: A) L2A, B) L2A con corrección geométrica, C) L1C con transferencia radiométrica y D) L1C con transferencia radiométrica más corrección geométrica. También se han generado máscaras de mar, costas y figuras comparativas.
>
> **Limitación importante:** la calibración L1C que se ha ejecutado es una transferencia lineal empírica hacia los valores BOA de L2A en dos posiciones de referencia. No equivale a una calibración absoluta con reflectancias de laboratorio certificadas. Esta limitación debe explicarse en la defensa y en el informe.

---

## 1. Estructura de carpetas

Los scripts usan rutas relativas mediante `Path(__file__).resolve()`. No dependen del nombre de usuario de Windows.

La estructura esperada es:

```text
CDIO/
├── data/
│   ├── images_l1c_mt_1/
│   │   ├── S2B_31TDF_20261127_0_L1C_blue.tif
│   │   ├── S2B_31TDF_20261127_0_L1C_green.tif
│   │   ├── S2B_31TDF_20261127_0_L1C_red.tif
│   │   └── S2B_31TDF_20261127_0_L1C_nir.tif
│   └── images_l2a_c1_mt_1/
│       ├── S2B_T31TDF_20261127T104907_L2A_blue.tif
│       ├── S2B_T31TDF_20261127T104907_L2A_green.tif
│       ├── S2B_T31TDF_20261127T104907_L2A_red.tif
│       └── S2B_T31TDF_20261127T104907_L2A_nir.tif
│
└── SESSION_21/
    ├── Data/
    │   ├── S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif
    │   └── S2L2A_TCI_corrected.tif
    ├── Results/
    │   ├── A_L2A_original/
    │   ├── B_L2A_geometric/
    │   ├── C_L1C_radiometric/
    │   ├── D_L1C_radiometric_geometric/
    │   ├── radiometric_calibration/
    │   ├── Figures/
    │   ├── Figures_ocean/
    │   ├── scenario_comparison.csv
    │   ├── coastline_comparison.csv
    │   ├── coastal_ocean_summary.csv
    │   └── coastline_geospatial_distance_comparison.csv
    ├── punts_gnss.csv
    ├── distancies_equip.csv
    ├── distancies_corregida.csv
    ├── comparacio_geometrica.csv
    ├── radiometric_calibration_config.csv
    └── *.py
```

Los nombres de carpetas y algunos ficheros auxiliares pueden variar ligeramente según la versión local del repositorio. Los directorios de resultados A, B, C y D son los que se usan en la fase final.

### Escenas descargadas

| Producto | STAC Item | Fecha de adquisición | Tesela | CRS de las bandas | Tamaño | Resolución |
|---|---|---|---|---|---:|---:|
| Sentinel-2 L2A Collection 1 | `S2B_T31TDF_20261127T104907_L2A` | 2026-11-27 10:49:43.985 UTC | 31TDF | EPSG:32631 | 713 × 431 | 10 m |
| Sentinel-2 L1C | `S2B_31TDF_20261127_0_L1C` | 2026-11-27 10:49:43.985 UTC | 31TDF | EPSG:32631 | 713 × 431 | 10 m |

**Para los resultados finales se utiliza L2A Collection 1**, guardado en `data/images_l2a_c1_mt_1`. No mezclar con la descarga L2A antigua de `data/images_mt_1`, que se utilizó en pruebas preliminares y tenía incertidumbres en la interpretación de escala/offset.

---

## 2. Preparación del entorno

Abrir Git Bash y entrar en la carpeta `SESSION_21`:

```bash
cd <ruta-del-proyecto>/CDIO/SESSION_21
```

Comprobar que Python y pip pertenecen al mismo entorno:

```bash
python --version
python -m pip --version
```

Las librerías utilizadas por los scripts incluyen:

```bash
python -m pip install numpy pandas rasterio matplotlib pyproj opencv-python-headless pystac-client
```

`opencv-python-headless` proporciona `cv2`, que se utiliza para el filtro bilateral y el etiquetado de componentes conectados. Si las librerías ya están instaladas en el entorno del proyecto, no hace falta volver a instalarlas.

**Regla de ejecución:** ejecutar los comandos desde `SESSION_21`, salvo que se indique lo contrario. Los scripts construyen las rutas a partir de su propia ubicación.

---

## 3. Flujo completo de trabajo

El orden recomendado para reproducir los resultados es:

1. Buscar y descargar L2A Collection 1 y L1C.
2. Comprobar la geometría y los metadatos de las bandas.
3. Medir y corregir la geometría.
4. Calcular y diagnosticar NDWI L2A (escenarios A y B).
5. Extraer las referencias radiométricas de las láminas.
6. Calibrar las bandas L1C y calcular NDWI (escenarios C y D).
7. Detectar agua, aislar el mar y extraer las costas.
8. Visualizar los cuatro resultados y comparar las distancias geográficas.

Los resultados numéricos de las siguientes secciones corresponden a las ejecuciones realizadas durante esta Session 21.

---

# 4. Explicación de los scripts

## 4.1. Búsqueda y descarga Sentinel-2

### `search_L2A_C1.py`

**Qué hace:** consulta el catálogo STAC de Earth Search para encontrar la escena L2A Collection 1 que cubre el AOI y la fecha de la campaña. Comprueba el identificador, la fecha, la tesela MGRS, el baseline y la nubosidad.

**Escena encontrada:** `S2B_T31TDF_20261127T104907_L2A`, baseline 05.13, tesela 31TDF.

**Cómo explicarlo:** STAC es el catálogo que permite localizar productos satelitales y obtener los enlaces a sus bandas sin descargar primero toda la colección.

### `download_L2A_C1.py`

**Qué hace:** descarga las bandas azul, verde, roja y NIR de la escena L2A Collection 1. Conserva los valores DN originales y escribe en el GeoTIFF los metadatos de escala y offset.

**Conversión utilizada después:**

\[
\rho_{BOA}=DN\cdot0.0001-0.1
\]

El DN igual a cero se trata como NoData y no debe convertirse en reflectancia.

**Cómo explicarlo:** las bandas descargadas son valores digitales; para obtener reflectancia BOA hay que aplicar la escala y el offset del producto una sola vez.

### `search_L1C.py`

**Qué hace:** busca en STAC el producto L1C de la misma fecha, tesela y adquisición.

**Escena encontrada:** `S2B_31TDF_20261127_0_L1C`.

### `download_L1C.py`

**Qué hace:** descarga las bandas B02, B03, B04 y B08 del producto L1C. Usa acceso público sin credenciales AWS y conserva los DN originales.

**Cómo explicarlo:** L1C contiene reflectancia TOA, es decir, la señal medida por el sensor antes de la corrección atmosférica que produce el producto L2A.

### `comprobar_L2A_C1.py`

**Qué hace:** compara las cuatro bandas L1C y L2A: CRS, tamaño, resolución, transformación afín, NoData, escala, offset y rango de DN.

**Resultado:** las cuatro bandas L1C y L2A comparten EPSG:32631, tamaño 713 × 431, resolución de 10 m y la misma transformación afín original. Las bandas L2A tienen escala 0.0001 y offset -0.1. El NIR L2A tiene 298.861 píxeles válidos; las bandas L1C y las otras bandas L2A tienen 298.869.

**Cómo explicarlo:** esta comprobación confirma que se pueden comparar píxel a píxel las bandas L1C y L2A sin remuestrearlas.

### Scripts auxiliares de inspección

- **`comprobar_bandas.py`:** inspección general de los GeoTIFF descargados (dimensiones, CRS, resolución, NoData y estadísticas).
- **`extraer_parametros_radiometricos.py`:** consulta metadatos XML/STAC para recuperar cuantificación y offsets oficiales del producto.
- **`inspeccionar_exif_laminas.py`:** inspecciona el EXIF de las fotografías de campo. Se observó que las fotos separadas de las láminas tenían exposiciones distintas, por lo que su brillo no se podía comparar directamente. La fotografía conjunta es preferible para identificar la diferencia visual entre las láminas.
- **`analizar_laminas.py`:** analiza regiones de interés (ROI) de la fotografía que contiene ambas láminas y calcula estadísticas de RGB/luminancia. Sus valores describen brillo de imagen, no reflectancia espectral certificada.

---

## 4.2. Calibración geométrica GNSS

### `comparar.py`

**Qué hace:** para cada posición GNSS abre una ventana alrededor del punto calculado sobre la imagen TCI. Se hacen varios clics sobre el centro del mismo objetivo visible en la imagen. El script promedia los clics y transforma tanto el punto GNSS como el punto marcado en la imagen a un CRS métrico (EPSG:25831).

Define:

\[
\Delta x=x_{imagen}-x_{GNSS}
\]

\[
\Delta y=y_{imagen}-y_{GNSS}
\]

\[
d=\sqrt{\Delta x^2+\Delta y^2}
\]

**Qué hace cada clic:** varios clics permiten reducir el error de selección del centro del objetivo. El programa guarda número de clics, dispersión, dx, dy y distancia 2D por punto.

**Comando inicial:**

```bash
python comparar.py --image original
```

Por defecto excluye G3 (SPP) y utiliza los registros restantes que están en `punts_gnss.csv`. El archivo de puntos debe contener las columnas `nom`, `lat`, `lon` y `metode`.

**Precisión sobre el número de puntos:** el CSV original contiene 12 registros. Con la exclusión de G3, la ejecución usada para estos resultados dejó 11 registros. Algunos registros son mediciones repetidas o muy próximas a posiciones anteriores; por eso 11 registros no equivalen necesariamente a 11 objetivos físicos independientes. Se conservaron para aprovechar las observaciones disponibles, pero debe explicarse esta circunstancia.

### `recalibrar.py`

**Qué hace:** calcula el desplazamiento común usando la media o la mediana de dx y dy y actualiza la transformación geográfica (geotransform) de la TCI. No cambia los valores RGB ni remuestrea la imagen.

El CSV define dx/dy como imagen menos GNSS. Por tanto, para corregir la imagen se aplica el desplazamiento opuesto:

\[
\Delta x_{corrección}=-\overline{\Delta x}
\]

\[
\Delta y_{corrección}=-\overline{\Delta y}
\]

**Comando usado:**

```bash
python recalibrar.py --estimator mean
```

**Salida principal:** `Data/S2L2A_TCI_corrected.tif`.

**Cómo explicarlo:** desplazar la georreferenciación no mueve los píxeles dentro de la matriz; cambia las coordenadas del mapa que corresponden a cada píxel.

### `comparar.py` sobre la imagen corregida

Tras generar la TCI corregida, se vuelven a marcar los mismos centros físicos:

```bash
python comparar.py --image corrected --output distancies_corregida.csv
```

Es importante marcar los mismos objetivos, no puntos parecidos.

### `resum_calibracio.py`

**Qué hace:** une las mediciones anteriores y posteriores por nombre de punto, calcula los residuos por punto y compara el RMSE 2D antes/después.

**Resultado obtenido:**

| Magnitud | Resultado |
|---|---:|
| Puntos comunes comparados | 11 |
| Media dx (imagen − GNSS) | +7.032 m |
| Mediana dx | +7.411 m |
| Desviación típica dx | 2.823 m |
| Error estándar dx | 0.851 m |
| Media dy (imagen − GNSS) | −3.897 m |
| Mediana dy | −3.843 m |
| Desviación típica dy | 1.987 m |
| Error estándar dy | 0.599 m |
| RMSE 2D antes | 8.687 m |
| RMSE 2D después | 3.104 m |
| Reducción del RMSE | 64.3 % |

El desplazamiento aplicado a la imagen es aproximadamente:

\[
(dx,dy)_{aplicado}=(-7.032,+3.897)\;m
\]

Su magnitud es:

\[
\sqrt{7.032^2+3.897^2}\approx8.04\;m
\]

**Importante al explicarlo:** el RMSE posterior se calculó volviendo a medir los mismos objetivos utilizados en el ajuste. Es una comprobación antes/después sobre los puntos de calibración, no una validación independiente con puntos de control reservados.

### `recalibrar_bandas.py`

**Qué hace:** genera versiones de las bandas espectrales L2A con el desplazamiento geométrico aplicado a su transformación afín. Mantiene los DN y no remuestrea los valores.

Esta operación permite que las bandas espectrales L2A tengan el mismo posicionamiento que la TCI corregida. Los NDWI B también se guardaron con la transformación corregida.

---

## 4.3. NDWI de L2A: escenarios A y B

### `calcular_NDWI_L2A_C1.py`

**Qué hace:**

1. Lee Green/B03 y NIR/B08 de L2A Collection 1.
2. Enmascara NoData y utiliza la máscara común de ambas bandas.
3. Convierte DN a reflectancia BOA mediante escala 0.0001 y offset -0.1.
4. Aplica filtro bilateral a Green y NIR para reducir ruido manteniendo los bordes.
5. Calcula el NDWI.
6. Guarda A con georreferenciación original y B con el desplazamiento geométrico aplicado.

La ecuación utilizada es:

\[
NDWI=\frac{Green-NIR}{Green+NIR}
\]

Se usa el criterio inicial:

\[
NDWI>0\Rightarrow agua
\]

**Parámetros del filtro bilateral:** `sigmaColor = 0.1`, `sigmaSpace = 2`.

**Salidas:**

- `Results/A_L2A_original/NDWI.tif`
- `Results/B_L2A_geometric/NDWI.tif`

**Cómo explicarlo:** NDWI resalta superficies de agua comparando la respuesta de la banda verde con la del infrarrojo cercano. El filtro bilateral suaviza variaciones locales sin difuminar tanto los límites como un filtro promedio.

### `diagnostico_NDWI_L2A_C1.py`

**Qué hace:** vuelve a calcular el NDWI y comprueba que coincide con el GeoTIFF guardado. Cuenta reflectancias negativas, NDWI por encima de 1 o por debajo de -1 y denominadores pequeños.

**Resultado:**

| Estadística A/B | Valor |
|---|---:|
| Píxeles válidos | 298.861 |
| NDWI mínimo | -0.831209 |
| NDWI máximo | 1.048967 |
| NDWI medio | 0.143404 |
| NDWI mediano | 0.397469 |
| Desviación típica | 0.614960 |
| NIR negativo | 810 píxeles (0.271 %) |
| NDWI > 1 | 810 píxeles (0.271 %) |
| Diferencia máxima frente al NDWI guardado | 0 |

Los 810 valores superiores a 1 coinciden con píxeles con NIR negativo después de aplicar el offset BOA. No se recortaron artificialmente a [-1, 1].

**Resultado clave:** A y B tienen exactamente los mismos valores NDWI por píxel. Solo cambia la georreferenciación.

---

## 4.4. Referencias y calibración radiométrica L1C

### `extraer_referencias_radiometricas.py`

**Qué hace:**

1. Lee las bandas L1C y L2A.
2. Comprueba que coinciden sus dimensiones, CRS y transformación afín original.
3. Proyecta las coordenadas GNSS a la imagen TCI para recortar el área de campaña.
4. Muestra los puntos GNSS sobre el recorte.
5. Permite hacer clic en el centro de la lámina oscura y después en el centro de la lámina clara.
6. Convierte esas posiciones visuales a filas/columnas de las bandas espectrales de 10 m.
7. Extrae DN L1C, reflectancia TOA L1C y reflectancia BOA L2A en esas posiciones.
8. Escribe `radiometric_reference_samples.csv` y `radiometric_calibration_config.csv`.

**Conversión L1C TOA:**

\[
\rho_{TOA}=\frac{DN+RADIO\_ADD\_OFFSET}{Q}
=\frac{DN-1000}{10000}
\]

**Conversión L2A BOA:**

\[
\rho_{BOA}=DN\cdot0.0001-0.1
\]

**Cómo explicarlo:** se identifican dos superficies de referencia, una oscura y otra clara. Para cada banda se obtiene el valor L1C y el valor BOA L2A en la posición correspondiente. Esos pares se usan para construir una transferencia lineal por banda.

### `calibrar_bandas_L1C.py`

**Qué hace:** lee el CSV de configuración y calcula una recta por banda:

\[
\rho_{BOA}=m\rho_{TOA}+b
\]

con:

\[
m=\frac{\rho_{bright}-\rho_{dark}}
{\rho_{TOA,bright}-\rho_{TOA,dark}}
\]

\[
b=\rho_{dark}-m\rho_{TOA,dark}
\]

Aplica la recta a todos los píxeles válidos de cada banda L1C, guarda las bandas calibradas del escenario C y crea las del escenario D con la misma corrección geométrica de traslación. No recorta reflectancias negativas ni valores superiores a 1: los conserva para poder diagnosticarlos.

**Referencias extraídas en las posiciones de las láminas:**

| Banda | DN L1C oscuro | DN L1C claro | TOA oscuro | TOA claro | BOA L2A oscuro | BOA L2A claro |
|---|---:|---:|---:|---:|---:|---:|
| B02 | 2253 | 5150 | 0.1253 | 0.4150 | 0.0525 | 0.5425 |
| B03 | 1894 | 5037 | 0.0894 | 0.4037 | 0.0490 | 0.5503 |
| B04 | 1807 | 5495 | 0.0807 | 0.4495 | 0.0603 | 0.5571 |
| B08 | 1882 | 5613 | 0.0882 | 0.4613 | 0.0828 | 0.5630 |

**Coeficientes de transferencia obtenidos:**

| Banda | Pendiente m | Intercepto b |
|---|---:|---:|
| B02 | 1.6914047545 | -0.1594330137 |
| B03 | 1.5949728124 | -0.0935905819 |
| B04 | 1.3470714164 | -0.0484086633 |
| B08 | 1.2870543294 | -0.0307181984 |

**Diagnóstico de las reflectancias calibradas:**

| Banda | Mínimo | Máximo | Media | Negativas | Mayores que 1 |
|---|---:|---:|---:|---:|---:|
| B02 | -0.003993 | 0.675275 | 0.058062 | 1 | 0 |
| B03 | 0.004660 | 1.058139 | 0.061627 | 0 | 1 |
| B04 | -0.005976 | 1.192918 | 0.043442 | 19.596 | 1 |
| B08 | -0.013343 | 1.042556 | 0.117998 | 98.885 | 1 |

Todas las bandas tienen 298.869 píxeles válidos.

### Limitación radiométrica que debe explicarse

La fotografía conjunta se analizó para distinguir la lámina oscura de la clara. Sus valores de luminancia sRGB linealizada fueron aproximadamente 0.009889 (oscura) y 0.410211 (clara). **Estos son valores de brillo digital de una fotografía, no reflectancias físicas por banda.** Una fotografía RGB normal tampoco proporciona una referencia NIR B08.

En la transferencia numérica implementada, los valores `rho_dark` y `rho_bright` se tomaron de L2A BOA en las dos posiciones seleccionadas, no de una medida espectral certificada de las láminas. Por tanto:

- Presentar los resultados como **transferencia radiométrica empírica L1C → L2A**.
- No afirmar que se ha obtenido una calibración absoluta de reflectancia de laboratorio.
- La presencia de muchos valores negativos en B08 indica que la transferencia debe interpretarse con cautela.
- No eliminar ni recortar los negativos sin una justificación física y metodológica.

---

## 4.5. NDWI L1C: escenarios C y D

### `calcular_NDWI_L1C_calibrado.py`

**Qué hace:** lee las bandas B03 y B08 calibradas para C y D, aplica el mismo filtro bilateral que en A/B y calcula NDWI con la misma fórmula y umbral.

**Salidas:**

- `Results/C_L1C_radiometric/NDWI.tif`
- `Results/D_L1C_radiometric_geometric/NDWI.tif`

**Resultados C/D:**

| Estadística | Valor |
|---|---:|
| Píxeles válidos | 298.869 |
| NDWI mínimo | -0.832783 |
| NDWI máximo | 5.560832 |
| NDWI medio | 0.431675 |
| NDWI mediano | 0.530161 |
| Desviación típica | 0.969142 |
| Reflectancia NIR negativa | 99.445 píxeles (33.274 %) |
| NDWI > 1 | 99.445 píxeles (33.274 %) |
| Denominador entre -0.01 y 0.01 | 2.432 píxeles |
| Agua con NDWI > 0 | 157.339 píxeles (52.64 %) |

**Cómo explicarlo:** C usa L1C convertido mediante la transferencia empírica; D utiliza las mismas reflectancias y añade la traslación geométrica. Por eso C y D tienen los mismos valores de NDWI y la misma máscara por píxel; cambia la ubicación geográfica.

**Advertencia:** el NDWI de C/D puede superar ampliamente 1 porque hay muchas reflectancias NIR negativas y algunos denominadores próximos a cero. No se deben comparar sus valores medios con A/B como si todos fueran reflectancias físicamente validadas. La clasificación con umbral 0 se ha conservado para completar la comparación pedida, pero los resultados radiométricos son provisionales.

---

## 4.6. Detección de agua y costa

### `detectar_costas_cuatro_escenarios.py`

**Qué hace:** procesa A, B, C y D con el mismo criterio `NDWI > 0`, genera una máscara de agua y detecta como costa los píxeles de agua que tienen al menos un vecino terrestre entre los cuatro vecinos directos (arriba, abajo, izquierda y derecha).

**Archivos generados en cada carpeta:**

- `Waterbody.tif`: 1 = agua, 0 = tierra, 255 = NoData.
- `Coastline.tif`: píxeles de agua adyacentes a tierra.

Esta primera versión detecta también regiones de agua interiores, como cuerpos de agua en campos o zonas urbanas.

**Resultados de la detección inicial:**

| Escenario | Píxeles agua | Tierra | Costa total | Agua % |
|---|---:|---:|---:|---:|
| A | 157.355 | 141.506 | 1.066 | 52.65 % |
| B | 157.355 | 141.506 | 1.066 | 52.65 % |
| C | 157.339 | 141.530 | 1.071 | 52.64 % |
| D | 157.339 | 141.530 | 1.071 | 52.64 % |

### `detectar_costas_solo_mar.py`

**Qué hace:** elimina las regiones de agua interiores conservando el componente conectado al borde inferior de la imagen, donde se encuentra el mar para este AOI. Utiliza componentes conectados con conectividad de ocho vecinos. Después calcula la línea de costa con conectividad de cuatro vecinos.

**Archivos generados en cada carpeta:**

- `Waterbody_ocean.tif`
- `Coastline_ocean.tif`

**Resultados finales de mar:**

| Escenario | Componentes de agua originales | Componentes retenidos | Píxeles interiores eliminados | Píxeles de mar | Píxeles de costa | Mar % de píxeles válidos |
|---|---:|---:|---:|---:|---:|---:|
| A | 20 | 1 | 1.112 | 156.243 | 710 | 52.28 % |
| B | 20 | 1 | 1.112 | 156.243 | 710 | 52.28 % |
| C | 23 | 1 | 1.077 | 156.262 | 710 | 52.28 % |
| D | 23 | 1 | 1.077 | 156.262 | 710 | 52.28 % |

**Cómo explicarlo:** se selecciona la masa de agua que llega hasta el borde inferior porque es la región conectada con el mar. Esta regla depende de que el AOI incluya el mar tocando ese borde; no debe aplicarse sin revisar a otra imagen o a otro AOI.

---

## 4.7. Visualización y comparación final

### `visualizar_costas_cuatro_escenarios.py`

Genera una primera comparación de las costas completas. Incluye detecciones interiores, por lo que es una visualización preliminar y no la figura final para evaluar la costa marítima.

### `visualizar_costas_solo_mar.py`

**Qué hace:** utiliza `Waterbody_ocean.tif` y `Coastline_ocean.tif`, carga una imagen RGB de fondo y dibuja exclusivamente la costa marítima. Genera figuras individuales, una figura de cuatro paneles y una superposición de las cuatro costas sobre la imagen L2A.

**Figuras finales a utilizar en el informe:**

- `Results/Figures_ocean/ocean_coastlines_four_scenarios.png`
- `Results/Figures_ocean/ocean_coastlines_all_over_L2A.png`
- `Results/Figures_ocean/ocean_coastline_map_comparison.png`

La figura de cuatro paneles permite comparar cada método sobre su imagen. La figura común permite ver juntas las cuatro costas en el mismo mapa.

### `comparar_distancias_geograficas_costas.py`

**Qué hace:** lee los píxeles de `Coastline_ocean.tif`, convierte sus centros a coordenadas UTM EPSG:32631 y calcula las distancias al píxel de costa más cercano del otro escenario. Calcula media, mediana, percentil 95, distancia máxima de vecino más cercano y una aproximación discreta de Hausdorff.

**Resultados:**

| Comparación | Media | Mediana | P95 | Máximo/Hausdorff discreto | Dentro de 5 m | Dentro de 10 m |
|---|---:|---:|---:|---:|---:|---:|
| A vs B | 5.442 m | 4.899 m | 8.040 m | 8.040 m | 82.54 % | 100 % |
| C vs D | 5.449 m | 4.899 m | 8.040 m | 8.040 m | 82.25 % | 100 % |
| A vs C | 0.155 m | 0 m | 0 m | 10.000 m | 98.45 % | 100 % |
| B vs D | 0.155 m | 0 m | 0 m | 10.000 m | 98.45 % | 100 % |

**Precisión sobre estas métricas:** se comparan nubes discretas de centros de píxel mediante vecino más cercano. No es una distancia entre curvas continuas emparejadas punto a punto ni una medida del error frente a una costa real. El resultado depende del muestreo de la línea a 10 m. La medida sirve para describir la separación relativa entre los conjuntos de píxeles de costa.

---

# 5. Lectura global de los resultados

## 5.1. Qué efecto tiene la corrección geométrica

- A y B tienen los mismos valores NDWI y la misma clasificación de agua en coordenadas de píxel.
- C y D también tienen los mismos valores NDWI y la misma clasificación en coordenadas de píxel.
- La corrección desplaza las georreferencias aproximadamente 8.04 m.
- La comparación de nubes de costa da una distancia media de vecino más cercano de 5.442 m para A-B y 5.449 m para C-D. Las distancias no son exactamente 8.04 m porque los píxeles de las líneas discretas pueden encontrar vecinos alternativos en la otra nube.

## 5.2. Qué efecto tiene la transferencia radiométrica

- La clasificación total de agua cambia en 58 píxeles entre A y C antes del filtrado de mar.
- Después de conservar solamente el mar, A tiene 156.243 píxeles de mar y C tiene 156.262.
- Ambas costas marítimas tienen 710 píxeles.
- La distancia media de vecino más cercano entre A-C y B-D es 0.155 m, con mediana y percentil 95 iguales a cero. Esto indica un trazado casi coincidente a escala de píxel, aunque hay al menos una diferencia local de un píxel.

## 5.3. Qué método escoger

Con los resultados disponibles, **B (Copernicus L2A con corrección geométrica)** es la opción más defendible como método final:

1. L2A proporciona reflectancia BOA directamente.
2. B añade el desplazamiento geométrico calculado con observaciones GNSS.
3. La transferencia L1C tiene limitaciones claras: especialmente, 33.274 % de reflectancias NIR calibradas son negativas y el NDWI llega a 5.56.
4. No hay una costa de referencia independiente para la fecha de campaña, por lo que no se puede afirmar que B sea objetivamente el más exacto. Es la opción mejor justificada por el procedimiento y los diagnósticos disponibles.

---

# 6. Archivos que se deben conservar y entregar

## Datos de entrada

- `punts_gnss.csv`
- `distancies_equip.csv`
- `distancies_corregida.csv`
- Las cuatro bandas L2A Collection 1.
- Las cuatro bandas L1C.
- La TCI original y la TCI corregida.
- Fotografías de las láminas y CSV de análisis correspondiente.

## Resultados numéricos

- `comparacio_geometrica.csv`
- `radiometric_calibration/radiometric_reference_samples.csv`
- `radiometric_calibration/calibration_coefficients.csv`
- `scenario_comparison.csv`
- `coastline_comparison.csv`
- `coastal_ocean_summary.csv`
- `coastline_ocean_comparison.csv`
- `coastline_geospatial_distance_comparison.csv`

## Rásteres principales

En cada escenario conservar:

- `NDWI.tif`
- `Waterbody_ocean.tif`
- `Coastline_ocean.tif`

Y también las bandas L1C calibradas de C y D y las bandas de entrada L1C/L2A.

## Figuras para el informe

Priorizar las figuras de `Results/Figures_ocean/`:

- Cuatro costas marítimas individuales en una figura de 2 × 2.
- Las cuatro costas superpuestas sobre L2A RGB.
- Mapa de comparación de las cuatro líneas.

No utilizar como figura final `coastline_overlays_four_scenarios.png` ni `coastline_all_scenarios_on_L2A.png` de la carpeta antigua `Figures/`, porque muestran también las detecciones interiores.

---

# 7. Guion corto para explicar el trabajo al profesor

1. **Datos:** localizamos por STAC las escenas L1C y L2A de la misma fecha y tesela y comprobamos que las bandas coinciden espacialmente.
2. **Geometría:** comparamos las posiciones GNSS con los centros de los objetivos marcados en la TCI. Calculamos los desplazamientos medios dx/dy y corregimos la georreferenciación sin modificar los valores de imagen.
3. **Radiometría:** convertimos los DN de L1C a TOA y los DN de L2A a BOA. Extraemos los valores oscuros y claros en las dos posiciones de las láminas y ajustamos una transferencia lineal independiente por banda.
4. **Índice:** aplicamos filtro bilateral y calculamos NDWI con Green y NIR.
5. **Agua/costa:** clasificamos agua con NDWI > 0, aislamos el componente conectado al borde del mar y extraemos los píxeles de costa.
6. **Comparación:** comparamos A, B, C y D sobre imágenes RGB y calculamos distancias entre las nubes de píxeles de costa en UTM.
7. **Conclusión:** B es la opción más defendible con los datos actuales, aunque no hay verdad terreno independiente y la transferencia L1C es empírica y presenta valores problemáticos en NIR.

---

# 8. Scripts preliminares o sustituidos

Estos scripts forman parte del proceso de pruebas, pero **no se deben volver a ejecutar como parte del flujo final**, salvo para reproducir una prueba concreta:

- `ndwi_denoising.py` con la colección antigua o el directorio `images_mt_1`: se utilizó en la descarga/prueba preliminar. Para resultados finales se usa `images_l2a_c1_mt_1` y `calcular_NDWI_L2A_C1.py`.
- `calcular_NDWI_L2A.py`: versión preliminar asociada a la descarga L2A antigua. Sustituida por `calcular_NDWI_L2A_C1.py`.
- `detectar_costas_L2A_C1.py`: versión inicial para A/B. Sustituida para la comparación final por `detectar_costas_cuatro_escenarios.py` y `detectar_costas_solo_mar.py`.
- `visualizar_costas_cuatro_escenarios.py`: dibuja las costas sin filtrar las masas de agua interiores. Para las figuras finales usar `visualizar_costas_solo_mar.py`.
- `calibracion_radiometrica_template.py`: plantilla original del repositorio. El flujo ejecutado utiliza `extraer_referencias_radiometricas.py` y `calibrar_bandas_L1C.py`.

---

# 9. Limitaciones que no se deben ocultar

1. **Número e independencia de puntos GNSS:** la ejecución geométrica documentada utilizó 11 registros después de excluir G3. Hay puntos repetidos o muy próximos en el CSV. No todos deben presentarse como objetivos físicos independientes.
2. **Validación geométrica:** el RMSE posterior se calculó con los mismos objetivos utilizados en el ajuste; no es una validación independiente.
3. **Referencia radiométrica:** la luminancia sRGB de una foto JPEG no es reflectancia de superficie. La transferencia implementada usa L2A BOA en las posiciones seleccionadas como referencia empírica.
4. **Valores NIR negativos:** aproximadamente el 33.274 % de los píxeles B08 calibrados son negativos. Esto causa NDWI superiores a 1 y puede volver inestable la interpretación radiométrica de C/D.
5. **Ausencia de verdad terreno de costa:** las distancias calculadas comparan los métodos entre sí, no su error respecto a una línea de costa medida en campo el 27 de noviembre de 2026.
6. **Filtro por borde inferior:** la identificación del mar se basa en que la masa oceánica está conectada al borde inferior de este recorte. Es una hipótesis válida para el AOI procesado, no una regla universal.

Estas limitaciones no impiden explicar y comparar los cuatro métodos, pero deben quedar reflejadas en el informe y en la presentación oral.

---

## Resumen final

La parte computacional de la Session 21 está ejecutada: escenas descargadas, bandas verificadas, calibración geométrica aplicada, transferencia radiométrica empírica calculada, cuatro NDWI generados, costas marítimas extraídas y resultados comparados y visualizados. La tarea restante es preparar el informe y la presentación con las figuras y las limitaciones indicadas en este README.
