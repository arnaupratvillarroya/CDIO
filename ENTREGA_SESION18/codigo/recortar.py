
import glob
import os
import rasterio
from rasterio.windows import Window

base = r"data\shadnagar_20261118"
out = os.path.join(base, "recortes")
os.makedirs(out, exist_ok=True)

files = glob.glob(base + r"\**\*_10m.jp2", recursive=True)

bands = ["B02", "B03", "B04", "B08"]

# Coordenadas del píxel central del target
row, col = 1391, 3892

for band in bands:
    path = next(f for f in files if f"_{band}_10m" in f)

    with rasterio.open(path) as src:
        window = Window(col, row, 1, 1)
        data = src.read(window=window)

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            width=1,
            height=1,
            transform=src.window_transform(window)
        )

        destination = os.path.join(out, band + ".tif")

        with rasterio.open(destination, "w", **profile) as dst:
            dst.write(data)

        print(band, "->", destination, "Valor:", data[0, 0])

print("Recortes terminados.")
