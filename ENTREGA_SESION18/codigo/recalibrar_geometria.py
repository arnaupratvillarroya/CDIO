
import rasterio
import numpy as np
from pathlib import Path
from pyproj import Transformer
from affine import Affine

# Escena de prueba
carpeta = Path(
    "data/shadnagar_10_fechas/S2B_20261118"
)

entrada = carpeta / "recorte_ampliado"
salida = carpeta / "recalibrado"

salida.mkdir(exist_ok=True)

# Ground Truth
lat_gt = 17.034261
lon_gt = 78.183078

# Utilizamos B04 para calcular el desplazamiento
with rasterio.open(entrada / "B04.tif") as src:

    x_detectado, y_detectado = src.xy(10, 10)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        src.crs,
        always_xy=True
    )

    x_gt, y_gt = transformer.transform(lon_gt, lat_gt)

    dx = x_detectado - x_gt
    dy = y_detectado - y_gt

    print("DESPLAZAMIENTO ORIGINAL")
    print(f"Delta X: {dx:.3f} m")
    print(f"Delta Y: {dy:.3f} m")

    # Corrección del georreferenciado
    correccion = Affine.translation(-dx, -dy)
    nuevo_transform = correccion * src.transform

# Aplicar la misma corrección a las cuatro bandas
for banda in ["B02", "B03", "B04", "B08"]:

    archivo = entrada / f"{banda}.tif"
    destino = salida / f"{banda}.tif"

    with rasterio.open(archivo) as src:

        perfil = src.profile.copy()
        perfil.update(transform=nuevo_transform)

        with rasterio.open(destino, "w", **perfil) as dst:
            dst.write(src.read())

    print(f"{banda}: recalibrada")

# Comprobar el resultado con B04
with rasterio.open(salida / "B04.tif") as src:

    x_corregido, y_corregido = src.xy(10, 10)

    error = np.sqrt(
        (x_corregido - x_gt)**2 +
        (y_corregido - y_gt)**2
    )

    print("\nRESULTADO DESPUES DE RECALIBRAR")
    print(f"X corregida: {x_corregido:.3f}")
    print(f"Y corregida: {y_corregido:.3f}")
    print(f"Error residual: {error:.6f} m")
