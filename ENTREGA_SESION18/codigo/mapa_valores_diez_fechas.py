
import os
import rasterio
import matplotlib.pyplot as plt
import numpy as np

base = r"data\shadnagar_10_fechas"

# Escenas disponibles
scenes = sorted(os.listdir(base))

print("Escenas disponibles:")
for i, scene in enumerate(scenes):
    print(i, "-", scene)

# Seleccionar escena
index = int(input("\nEscribe el número de la escena: "))
scene = scenes[index]

# Seleccionar banda
band = input("Escribe la banda (B02, B03, B04 o B08): ").upper()

path = os.path.join(
    base, scene, "recorte_ampliado", band + ".tif"
)

with rasterio.open(path) as src:
    image = src.read(1)

plt.figure(figsize=(10, 8))
plt.imshow(image, cmap="gray", interpolation="nearest")
plt.colorbar(label="Reflectancia digital")
plt.title(scene + " - " + band)
plt.xlabel("Columna")
plt.ylabel("Fila")
plt.xticks(np.arange(image.shape[1]))
plt.yticks(np.arange(image.shape[0]))
plt.grid(color="red", linewidth=0.4)
plt.show()
