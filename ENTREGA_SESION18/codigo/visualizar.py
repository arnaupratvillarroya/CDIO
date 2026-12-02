
import os
from utils import show_geotiff

base = r"data\shadnagar_20261118\recortes"

for band in ["B02", "B03", "B04", "B08"]:
    path = os.path.join(base, band + ".tif")
    print("Visualizando banda:", band)
    show_geotiff(path, title=band)
