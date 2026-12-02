
import rasterio
import numpy as np
import csv
from pathlib import Path
from pyproj import Transformer

carpeta = Path("data/shadnagar_10_fechas")
resultados = []

lat_gt = 17.034261
lon_gt = 78.183078

for escena in sorted(carpeta.iterdir()):

    archivo = escena / "recorte_ampliado" / "B04.tif"

    if not archivo.exists():
        continue

    with rasterio.open(archivo) as src:

        # Centro visualmente identificado del target
        x_detectado, y_detectado = src.xy(10, 10)

        # Transformar Ground Truth al CRS de la imagen
        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        x_gt, y_gt = transformer.transform(lon_gt, lat_gt)

        dx = x_detectado - x_gt
        dy = y_detectado - y_gt
        error = np.sqrt(dx**2 + dy**2)

        resultados.append([
            escena.name,
            src.crs.to_string(),
            x_detectado,
            y_detectado,
            dx,
            dy,
            error
        ])

        print(f"\n{escena.name}")
        print(f"Error X: {dx:.3f} m")
        print(f"Error Y: {dy:.3f} m")
        print(f"Error geometrico: {error:.3f} m")

# Calcular RMSE global de las diez escenas
errores = np.array([fila[6] for fila in resultados])
rmse_global = np.sqrt(np.mean(errores**2))

print("\n" + "=" * 50)
print(f"RMSE GLOBAL: {rmse_global:.3f} m")

# Guardar resultados
with open("resultados_geometria_10_fechas.csv",
          "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)
    writer.writerow([
        "Escena", "CRS", "X_detectado", "Y_detectado",
        "Delta_X", "Delta_Y", "Error_geometrico_m"
    ])
    writer.writerows(resultados)

print("\nResultados guardados en resultados_geometria_10_fechas.csv")
print("\nRMSE POR SATELITE")

for satelite in ["S2A", "S2B", "S2C"]:
    errores_sat = [
        fila[6] for fila in resultados
        if fila[0].startswith(satelite)
    ]

    rmse = np.sqrt(np.mean(np.array(errores_sat)**2))

    print(f"{satelite}: {rmse:.3f} m")