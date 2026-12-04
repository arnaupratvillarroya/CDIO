
import rasterio
import matplotlib.pyplot as plt
import numpy as np

original = "data/processed/EETAC_TCI_crop.tif"
corrected = "data/processed/EETAC_TCI_crop_corrected.tif"

with rasterio.open(original) as src:
    img_original = src.read()

with rasterio.open(corrected) as src:
    img_corrected = src.read()

# Si la imagen tiene 3 bandas, las representamos en RGB
if img_original.shape[0] >= 3:
    rgb_original = np.moveaxis(img_original[:3], 0, -1)
    rgb_corrected = np.moveaxis(img_corrected[:3], 0, -1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].imshow(rgb_original)
    axes[0].set_title("Imagen original")

    axes[1].imshow(rgb_corrected)
    axes[1].set_title("Imagen corregida")

else:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].imshow(img_original[0], cmap="gray")
    axes[0].set_title("Imagen original")

    axes[1].imshow(img_corrected[0], cmap="gray")
    axes[1].set_title("Imagen corregida")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
