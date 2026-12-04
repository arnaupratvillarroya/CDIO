
import rasterio
import numpy as np

original = "data/processed/EETAC_TCI_crop.tif"
corrected = "data/processed/EETAC_TCI_crop_corrected.tif"

with rasterio.open(original) as src1:
    original_data = src1.read()
    original_transform = src1.transform

with rasterio.open(corrected) as src2:
    corrected_data = src2.read()
    corrected_transform = src2.transform

# Comprobar que los píxeles no han cambiado
same_pixels = np.array_equal(original_data, corrected_data)

# Comprobar el desplazamiento geográfico
dx_check = corrected_transform.c - original_transform.c
dy_check = corrected_transform.f - original_transform.f

print("¿Los píxeles son idénticos?:", same_pixels)
print(f"Desplazamiento X: {dx_check:.3f} m")
print(f"Desplazamiento Y: {dy_check:.3f} m")
