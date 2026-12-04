# crop_eetac.py

from pathlib import Path

import rasterio
from rasterio.windows import from_bounds, Window
from pyproj import Transformer

# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

# Imagen original. Puedes indicar aquí su ruta relativa
# desde la carpeta donde ejecutas el programa.
INPUT_TIF = Path(
    "S2L2Ax10_T31TDF-4add25bb9-20261127_TCI.tif"
)

# Imagen recortada que utilizaremos después.
OUTPUT_TIF = Path("data/processed/EETAC_TCI_crop.tif")

# Coordenadas publicadas de la EETAC (latitud, longitud).
EETAC_LAT = 41 + 16/60 + 31/3600
EETAC_LON = 1 + 59/60 + 13/3600

# Anchura y altura del recorte, en metros.
CROP_SIZE = 700


# --------------------------------------------------
# RECORTE
# --------------------------------------------------

def main():

    if not INPUT_TIF.exists():
        raise FileNotFoundError(
            f"No se encuentra la imagen original: {INPUT_TIF.resolve()}"
        )

    OUTPUT_TIF.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(INPUT_TIF) as src:

        if src.crs is None:
            raise ValueError("La imagen no tiene un sistema de coordenadas (CRS).")

        # Convertir las coordenadas geográficas de la EETAC
        # al sistema de coordenadas de la imagen.
        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        x, y = transformer.transform(EETAC_LON, EETAC_LAT)

        # Crear un cuadrado de 700 x 700 metros alrededor de la EETAC.
        half_size = CROP_SIZE / 2

        left = x - half_size
        right = x + half_size
        bottom = y - half_size
        top = y + half_size

        # Convertir los límites geográficos a una ventana de píxeles.
        window = from_bounds(
            left, bottom, right, top,
            transform=src.transform
        )

        # Evitar intentar leer píxeles que estén fuera de la imagen.
        image_window = Window(0, 0, src.width, src.height)
        window = window.intersection(image_window)

        if window.width <= 0 or window.height <= 0:
            raise ValueError(
                "La zona de la EETAC no está dentro de la imagen original."
            )

        window = window.round_offsets().round_lengths()

        # Leer todos los canales de la zona seleccionada.
        cropped = src.read(window=window)

        # Actualizar la georreferenciación del nuevo GeoTIFF.
        profile = src.profile.copy()
        profile.update(
            width=cropped.shape[2],
            height=cropped.shape[1],
            transform=src.window_transform(window)
        )

        with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
            dst.write(cropped)

    print("Recorte completado.")
    print(f"Imagen guardada en: {OUTPUT_TIF.resolve()}")
    print(f"Dimensiones: {cropped.shape[2]} x {cropped.shape[1]} píxeles")


if __name__ == "__main__":
    main()