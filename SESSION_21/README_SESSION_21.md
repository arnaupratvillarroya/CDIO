# Session 21 – geometric and radiometric calibration

Los scripts mantienen rutas absolutas, tal como utiliza el equipo. La carpeta de trabajo común está fijada en:

```text
C:\Users\Usuario\Desktop\CDIO\SESSION_21
```

**Importante:** todos los miembros deben tener la carpeta en esa misma ubicación y mantener los nombres de archivos y carpetas. No se utilizan rutas relativas dentro de los scripts.

## 1. Calibración geométrica

Los siguientes archivos deben estar en la carpeta `SESSION_21` indicada arriba:

- `comparar.py`
- `recalibrar.py`
- `resum_calibracio.py`
- `punts_gnss.csv`
- `distancies_equip.csv` (el CSV original del equipo; no se incluye en este ZIP para no sobrescribir vuestros datos).

La imagen original y la corregida deben estar en `Data`:

```text
C:\Users\Usuario\Desktop\CDIO\SESSION_21\Data\S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif
C:\Users\Usuario\Desktop\CDIO\SESSION_21\Data\S2L2A_TCI_corrected.tif
```

Abrir CMD y ejecutar:

```bat
cd /d C:\Users\Usuario\Desktop\CDIO\SESSION_21
python comparar.py --image original
python recalibrar.py --estimator mean
python comparar.py --image corrected
python resum_calibracio.py
```

En la imagen corregida hay que medir los mismos centros físicos de los puntos que en la imagen original. El resumen compara los residuos antes y después por punto.

El enunciado pide nueve puntos. El CSV actual contiene 12 registros y el código original excluye G3, de modo que quedan 11. Confirmad cuáles son los nueve puntos físicos antes de considerar definitiva la calibración.

`mean` conserva el comportamiento del script original. También se puede probar `median` y comparar el resultado medido en la imagen corregida.

## 2. Calibración radiométrica

`calibracion_radiometrica_template.py` implementa una calibración lineal de dos puntos por banda. Copiad `radiometric_calibration_config_TEMPLATE.csv` como `radiometric_calibration_config.csv` y rellenad los valores medidos. Las rutas de entrada y salida del CSV ya son absolutas; comprobad que los nombres de las bandas coinciden con los archivos L1C descargados.

Hay que completar:

- `input_tif`: TIFF de la banda L1C descargada.
- `dn_dark` y `dn_bright`: valores medios DN medidos sobre las láminas oscura y clara en la imagen L1C.
- `rho_dark` y `rho_bright`: reflectancias obtenidas de las fotografías de campo.
- `output_tif`: ruta absoluta del TIFF de reflectancia resultante.

No se han introducido valores de calibración inventados. Las imágenes TCI son productos RGB y no sustituyen a las bandas espectrales Green y NIR necesarias para calcular NDWI.

## 3. Aplicación sobre la línea de costa

El trabajo exige cuatro casos:

1. Copernicus L2A.
2. L2A después de corregir dx y dy.
3. L1C después de calibración radiométrica.
4. L1C después de calibración radiométrica y corrección geométrica.

Para cada caso hay que generar NDWI, máscara de agua y línea de costa para la misma AOI y fecha, y después comparar visualmente los resultados sobre el mapa y la imagen satelital. La pipeline general del repositorio no orquesta todavía estos cuatro casos específicos de Session 21.

Para terminar hacen falta las bandas L1C y L2A Green/NIR, las mediciones de reflectancia de las láminas y confirmar la fecha/AOI de la campaña.
