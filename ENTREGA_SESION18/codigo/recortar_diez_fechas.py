
import os
import glob
import rasterio
from rasterio.windows import Window

base = r"data\shadnagar_10_fechas"

bands = ["B02", "B03", "B04", "B08"]

# Coordenadas geográficas del target
lat = 17.034261
lon = 78.183078

# Tamaño de la ventana: 21 x 21 píxeles
window_size = 21
half = window_size // 2

for scene in sorted(os.listdir(base)):

    scene_folder = os.path.join(base, scene)

    if not os.path.isdir(scene_folder):
        continue

    print("\nEscena:", scene)

    jp2_files = glob.glob(
        os.path.join(scene_folder, "**", "*.jp2"),
        recursive=True
    )

    output_folder = os.path.join(
        scene_folder, "recorte_ampliado"
    )
    os.makedirs(output_folder, exist_ok=True)

    for band in bands:

        matches = [
            p for p in jp2_files
            if f"_{band}_10m.jp2" in p
        ]

        if not matches:
            print("  No se encuentra", band)
            continue

        with rasterio.open(matches[0]) as src:

            from rasterio.warp import transform

            x, y = transform(
                "EPSG:4326",
                src.crs,
                [lon],
                [lat]
            )

            row, col = src.index(x[0], y[0])

            # Ventana centrada en el píxel del Ground Truth
            window = Window(
                col - half,
                row - half,
                window_size,
                window_size
            )

            data = src.read(window=window)

            profile = src.profile.copy()
            profile.update(
                driver="GTiff",
                width=data.shape[2],
                height=data.shape[1],
                transform=src.window_transform(window)
            )

            destination = os.path.join(
                output_folder, band + ".tif"
            )

            with rasterio.open(destination, "w", **profile) as dst:
                dst.write(data)

            print(
                f"  {band}: recorte {data.shape[2]} x "
                f"{data.shape[1]} -> {destination}"
            )

print("\nRecortes ampliados terminados.")
