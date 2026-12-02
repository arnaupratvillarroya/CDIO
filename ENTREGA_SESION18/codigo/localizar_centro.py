
import rasterio
import numpy as np

path = r"data\shadnagar_20261118\recorte_ampliado\B04.tif"

with rasterio.open(path) as src:
    image = src.read(1)

print("Matriz de valores B04:")
print(image)

# Centro del recorte
print("\nCentro del recorte: fila 10, columna 10")

# Coordenadas de los 10 píxeles más brillantes
indices = np.dstack(
    np.unravel_index(np.argsort(image.ravel())[-10:], image.shape)
)[0]

print("\n10 píxeles con mayor intensidad:")
for row, col in indices[::-1]:
    print(
        "Fila:", row,
        "Columna:", col,
        "Valor:", image[row, col]
    )
