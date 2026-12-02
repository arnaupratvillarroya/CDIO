
import rasterio
import numpy as np
import matplotlib.pyplot as plt

base = r"data\shadnagar_20261118\recorte_ampliado"

with rasterio.open(base + r"\B04.tif") as src:
    red = src.read(1)

with rasterio.open(base + r"\B03.tif") as src:
    green = src.read(1)

with rasterio.open(base + r"\B02.tif") as src:
    blue = src.read(1)

rgb = np.dstack((red, green, blue)).astype(float)

# Normalización para visualizar
for i in range(3):
    low, high = np.percentile(rgb[:, :, i], [2, 98])
    rgb[:, :, i] = np.clip((rgb[:, :, i] - low) / (high - low), 0, 1)

plt.figure(figsize=(8, 8))
plt.imshow(rgb)
plt.title("Sentinel-2 - Shadnagar - RGB")
plt.axis("off")
plt.show()
