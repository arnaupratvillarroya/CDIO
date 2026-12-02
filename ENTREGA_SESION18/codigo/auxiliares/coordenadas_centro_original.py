
import glob
import rasterio
import math

base = r"data\shadnagar_20261118"

# Coordenadas Ground Truth en UTM
gt_x = 838900.906054
gt_y = 1886104.927739

for band in ["B02", "B03", "B04", "B08"]:

    files = glob.glob(
        base + r"\**\*_10m.jp2",
        recursive=True
    )

    path = next(
        p for p in files
        if "_" + band + "_10m" in p
    )

    with rasterio.open(path) as src:

        # Centro detectado: fila 1391, columna 3892
        x, y = src.xy(1391, 3892)

        # Diferencias respecto al Ground Truth
        dx = x - gt_x
        dy = y - gt_y

        # Error geométrico
        error = math.sqrt(dx**2 + dy**2)

        print(f"\nBanda {band}")
        print(f"X detectado: {x:.6f}")
        print(f"Y detectado: {y:.6f}")
        print(f"Diferencia X: {dx:.6f} m")
        print(f"Diferencia Y: {dy:.6f} m")
        print(f"Error geométrico: {error:.6f} m")

print("\nGround Truth:")
print(f"X = {gt_x}")
print(f"Y = {gt_y}")
