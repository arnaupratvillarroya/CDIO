# Session 21 — comandos para Git Bash (Windows)

## 1. Descargar el repositorio

```bash
git clone https://github.com/arnaupratvillarroya/CDIO.git
cd CDIO
```

## 2. Crear el entorno e instalar las librerías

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

## 4. Comprobar las bandas

```bash
python comprobar_bandas.py
python comprobar_L2A_C1.py
```

## 5. Calibración geométrica

```bash
python comparar.py --image original
python recalibrar.py --estimator mean
python comparar.py --image corrected --output distancies_corregida.csv
python resum_calibracio.py
python recalibrar_bandas.py
```

## 6. NDWI L2A — escenarios A y B

```bash
python calcular_NDWI_L2A_C1.py
python diagnostico_NDWI_L2A_C1.py
```

## 7. Referencias y calibración radiométrica L1C

```bash
python extraer_referencias_radiometricas.py
python calibrar_bandas_L1C.py
```

## 8. NDWI L1C — escenarios C y D

```bash
python calcular_NDWI_L1C_calibrado.py
```

## 9. Detección de agua y costa

```bash
python detectar_costas_cuatro_escenarios.py
python detectar_costas_solo_mar.py
```

## 10. Figuras y comparación final

```bash
python visualizar_costas_solo_mar.py
python comparar_distancias_geograficas_costas.py
```
