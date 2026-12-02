
import os
import glob
import zipfile
import rasterio
from rasterio.warp import transform

# Carpeta donde están los ZIP originales
downloads = os.path.join(
    os.environ["USERPROFILE"], "Downloads"
)

# Carpeta de destino
output_base = r"data\shadnagar_10_fechas"
os.makedirs(output_base, exist_ok=True)

# Coordenadas geográficas del target
lat = 17.034261
lon = 78.183078

bands = ["B02", "B03", "B04", "B08"]

# Buscar los ZIP Sentinel-2 L2A
zip_files = sorted(
    glob.glob(os.path.join(downloads, "S2*_MSIL2A_*.SAFE.zip"))
)

print("ZIP encontrados:", len(zip_files))

if len(zip_files) != 10:
    print("ERROR: Se esperaban 10 imágenes.")
    for f in zip_files:
        print(os.path.basename(f))
    raise SystemExit

for zip_path in zip_files:

    filename = os.path.basename(zip_path)

    # Identificar fecha y satélite
    satellite = filename[:3]
    date = filename[11:19]

    scene_name = f"{satellite}_{date}"
    scene_folder = os.path.join(output_base, scene_name)

    os.makedirs(scene_folder, exist_ok=True)

    print("\nProcesando:", filename)

    # Extraer únicamente las cuatro bandas de 10 m
    with zipfile.ZipFile(zip_path, "r") as z:
        members = [
            name for name in z.namelist()
            if "/IMG_DATA/R10m/" in name
            and any(f"_{band}_10m.jp2" in name for band in bands)
        ]

        z.extractall(scene_folder, members)

    # Localizar las bandas extraídas
    jp2_files = glob.glob(
        os.path.join(scene_folder, "**", "*.jp2"),
        recursive=True
    )

    for band in bands:

        matches = [
            p for p in jp2_files
            if f"_{band}_10m.jp2" in p
        ]

        if not matches:
            print("  No se encontró la banda", band)
            continue

        path = matches[0]

        with rasterio.open(path) as src:

            # Transformar Ground Truth a CRS de la imagen
            x, y = transform(
                "EPSG:4326",
                src.crs,
                [lon],
                [lat]
            )

            # Obtener fila y columna correspondientes
            row, col = src.index(x[0], y[0])

            # Comprobar que el punto está dentro de la imagen
            if not (0 <= row < src.height and 0 <= col < src.width):
                print("  Target fuera de la imagen:", band)
                continue

            print(
                f"  {band}: fila={row}, columna={col}, "
                f"CRS={src.crs}"
            )

print("\nExtracción terminada.")
