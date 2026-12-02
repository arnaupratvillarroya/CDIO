
import glob
import os
import rasterio
from rasterio.windows import Window

base = r"data\shadnagar_20261118"
out = os.path.join(base, "recorte_ampliado")
os.makedirs(out, exist_ok=True)

files = glob.glob(base + r"\**\*_10m.jp2", recursive=True)

bands = ["B02", "B03", "B04", "B08"]

row, col = 1391, 3892
size = 21

for band in bands:
    path = next(f for f in files if f"_{band}_10m" in f)

    with rasterio.open(path) as src:
        window = Window(col - size//2, row - size//2, size, size)
        data = src.read(window=window)

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            width=size,
            height=size,
            transform=src.window_transform(window)
        )

        dest = os.path.join(out, band + ".tif")

        with rasterio.open(dest, "w", **profile) as dst:
            dst.write(data)

    print("Guardado:", dest)

print("Los cuatro recortes están preparados.")
