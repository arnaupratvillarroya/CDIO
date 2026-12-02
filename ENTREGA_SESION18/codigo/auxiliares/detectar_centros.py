
import rasterio
import numpy as np
from pathlib import Path

carpeta = Path("data/shadnagar_10_fechas")

print("DETECCION PRELIMINAR DEL CENTRO DEL TARGET")
print("Metodo: centroide de los 10 pixeles mas brillantes de B04")
print("=" * 65)

for escena in sorted(carpeta.iterdir()):

    if not escena.is_dir():
        continue

    archivo = escena / "recorte_ampliado" / "B04.tif"

    if not archivo.exists():
        continue

    with rasterio.open(archivo) as src:
        image = src.read(1)

    # Ignorar los ceros que pueden aparecer fuera de la imagen
    # en los recortes cercanos al borde del raster.
    validos = np.argwhere(image > 0)

    if len(validos) < 10:
        print(f"\n{escena.name}: datos insuficientes")
        continue

    valores = image[validos[:, 0], validos[:, 1]]

    # Seleccionar los 10 pixeles de mayor intensidad
    indices = np.argsort(valores)[-10:]
    pixeles = validos[indices]

    # Calcular el centroide de esos 10 pixeles
    centro_fila = np.mean(pixeles[:, 0])
    centro_columna = np.mean(pixeles[:, 1])

    print(f"\nEscena: {escena.name}")
    print(f"Centroide detectado: fila {centro_fila:.2f}, "
          f"columna {centro_columna:.2f}")
    print("10 pixeles mas brillantes:")

    for fila, columna in pixeles[::-1]:
        print(
            f"  Fila {fila:2d}, columna {columna:2d}, "
            f"valor {image[fila, columna]}"
        )
