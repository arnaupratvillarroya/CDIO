
import rasterio
import numpy as np
import csv
from pathlib import Path
from pyproj import Transformer
from affine import Affine

carpeta_base = Path("data/shadnagar_10_fechas")

lat_gt = 17.034261
lon_gt = 78.183078

bandas = ["B02", "B03", "B04", "B08"]

resultados = []

print("RECALIBRACION GEOMETRICA DE LAS 10 ESCENAS")
print("=" * 65)

for escena in sorted(carpeta_base.iterdir()):

    entrada = escena / "recorte_ampliado"
    salida = escena / "recalibrado"

    archivo_b04 = entrada / "B04.tif"

    if not archivo_b04.exists():
        continue

    with rasterio.open(archivo_b04) as src:

        # Centro asumido del target
        x_detectado, y_detectado = src.xy(10, 10)

        # Transformar Ground Truth al CRS de la escena
        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        x_gt, y_gt = transformer.transform(
            lon_gt, lat_gt
        )

        dx = x_detectado - x_gt
        dy = y_detectado - y_gt

        error_antes = np.sqrt(dx**2 + dy**2)

        # Correccion del georreferenciado
        correccion = Affine.translation(-dx, -dy)

    salida.mkdir(exist_ok=True)

    # Aplicar la correccion a las cuatro bandas
    for banda in bandas:

        archivo = entrada / f"{banda}.tif"
        destino = salida / f"{banda}.tif"

        with rasterio.open(archivo) as src:

            perfil = src.profile.copy()
            perfil.update(
                transform=correccion * src.transform
            )

            with rasterio.open(destino, "w", **perfil) as dst:
                dst.write(src.read())

    # Comprobar el error residual con B04
    with rasterio.open(salida / "B04.tif") as src:

        x_nuevo, y_nuevo = src.xy(10, 10)

        error_despues = np.sqrt(
            (x_nuevo - x_gt)**2 +
            (y_nuevo - y_gt)**2
        )

    resultados.append([
        escena.name,
        dx,
        dy,
        error_antes,
        error_despues
    ])

    print(f"\n{escena.name}")
    print(f"Desplazamiento X: {dx:.3f} m")
    print(f"Desplazamiento Y: {dy:.3f} m")
    print(f"Error antes: {error_antes:.3f} m")
    print(f"Error despues: {error_despues:.6f} m")
    print("Cuatro bandas recalibradas correctamente.")

# Guardar tabla de resultados
with open(
    "resultados_recalibracion_10_fechas.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Escena",
        "Desplazamiento_X_m",
        "Desplazamiento_Y_m",
        "Error_antes_m",
        "Error_despues_m"
    ])

    writer.writerows(resultados)

print("\n" + "=" * 65)
print("RECALIBRACION FINALIZADA")
print(f"Escenas procesadas: {len(resultados)}")
print("CSV: resultados_recalibracion_10_fechas.csv")
