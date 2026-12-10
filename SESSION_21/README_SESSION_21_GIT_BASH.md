# Session 21 — instrucciones de ejecución (Git Bash)

Sigue los pasos en orden. Todos los comandos están pensados para **Git Bash en Windows**. No ejecutes `comprobar_bandas.py`: es una versión antigua que busca una carpeta y nombres L2A que ya no utilizamos.

## 1. Clonar el repositorio

```bash
cd ~/Desktop
git clone https://github.com/arnaupratvillarroya/CDIO.git
cd CDIO
```

Si ya tienes el repositorio clonado, no repitas `git clone`. Entra en él y actualízalo:

```bash
cd ~/Desktop/CDIO
git pull origin main
```

## 2. Crear el entorno e instalar las librerías

Ejecuta estos comandos desde la carpeta raíz `CDIO`:

```bash
python --version
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas rasterio matplotlib pyproj opencv-python-headless pystac-client
```

## 3. Entrar en Session 21

```bash
cd SESSION_21
```

## 4. Buscar y descargar TODAS las bandas Sentinel-2 necesarias

Estos scripts descargan las bandas espectrales desde el catálogo/datos públicos. Hace falta conexión a Internet.

```bash
python search_L2A_C1.py
python download_L2A_C1.py
python search_L1C.py
python download_L1C.py
```

Las bandas deben quedar en estas carpetas del repositorio:

- `../data/images_l2a_c1_mt_1/` — bandas L2A Collection 1: blue, green, red y nir.
- `../data/images_l1c_mt_1/` — bandas L1C: blue, green, red y nir.

## 5. Comprobar que las bandas se han descargado correctamente

```bash
python comprobar_L2A_C1.py
```

No ejecutes `comprobar_bandas.py`: busca archivos L2A antiguos en `data/images_mt_1/`.

## 6. Comprobar que están los datos auxiliares incluidos en el repositorio

Estos archivos no son las bandas Sentinel-2; son los datos de la campaña que deben venir con el repositorio:

```bash
ls Data/S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif
ls Data/Calibration_photos/
ls punts_gnss.csv
```

Si alguno de estos comandos indica que no existe el archivo o la carpeta, detén el proceso: no se puede reconstruir esa información con los comandos de descarga de bandas. Actualiza el repositorio (`git pull origin main`) y comprueba que quien mantiene el repositorio haya subido esos archivos.

## 7. Calibración geométrica

```bash
python comparar.py --image original
python recalibrar.py --estimator mean
python comparar.py --image corrected --output distancies_corregida.csv
python resum_calibracio.py
python recalibrar_bandas.py
```

`comparar.py` y `recalibrar.py` pueden requerir interacción con las ventanas de selección de puntos. Hay que seguir las indicaciones que aparecen en pantalla y seleccionar los objetivos de la imagen.

## 8. NDWI L2A — escenarios A y B

```bash
python calcular_NDWI_L2A_C1.py
python diagnostico_NDWI_L2A_C1.py
```

## 9. Referencias y calibración radiométrica L1C

```bash
python extraer_referencias_radiometricas.py
python calibrar_bandas_L1C.py
```

`extraer_referencias_radiometricas.py` abre una ventana para seleccionar primero la lámina oscura y después la lámina clara. Es necesario tener las fotografías de calibración en `Data/Calibration_photos/`.

## 10. NDWI L1C — escenarios C y D

```bash
python calcular_NDWI_L1C_calibrado.py
```

## 11. Detección de agua y extracción de costa

```bash
python detectar_costas_cuatro_escenarios.py
python detectar_costas_solo_mar.py
```

## 12. Generar las figuras y comparar las costas

```bash
python visualizar_costas_solo_mar.py
python comparar_distancias_geograficas_costas.py
```

Las figuras finales se guardan en `Results/Figures_ocean/`.

## 13. Volver a la raíz del repositorio (si se necesita)

```bash
cd ..
```
