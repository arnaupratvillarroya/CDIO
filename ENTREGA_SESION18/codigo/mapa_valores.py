
import rasterio
import matplotlib.pyplot as plt
import numpy as np

path = r"data\shadnagar_20261118\recorte_ampliado\B04.tif"

with rasterio.open(path) as src:
    image = src.read(1)

plt.figure(figsize=(10, 8))
plt.imshow(image, cmap="gray", interpolation="nearest")
plt.colorbar(label="Reflectancia digital")
plt.title("B04 - Target Shadnagar")
plt.xlabel("Columna")
plt.ylabel("Fila")
plt.xticks(np.arange(21))
plt.yticks(np.arange(21))
plt.grid(color="red", linewidth=0.4)
plt.show()

