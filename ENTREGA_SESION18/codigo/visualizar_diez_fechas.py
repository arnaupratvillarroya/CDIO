
import os
from utils import show_geotiff

base = r"data\shadnagar_10_fechas"

bands = ["B02", "B03", "B04", "B08"]

for scene in sorted(os.listdir(base)):

    folder = os.path.join(
        base, scene, "recorte_ampliado"
    )

    if not os.path.isdir(folder):
        continue

    print("\nVisualizando escena:", scene)

    for band in bands:

        path = os.path.join(folder, band + ".tif")

        if os.path.exists(path):
            print("Visualizando:", band)
            show_geotiff(path, title=scene + " - " + band)
