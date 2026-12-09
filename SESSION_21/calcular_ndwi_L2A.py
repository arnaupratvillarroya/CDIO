
from pathlib import Path
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt
from skimage.restoration import denoise_bilateral

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

SCENE_ID = "S2B_31TDF_20261127_0_L2A"

ORIGINAL_DIR = PROJECT_DIR / "data" / "images_mt_1"
CORRECTED_DIR = BASE_DIR / "Data" / "L2A_geometric_corrected"

OUTPUT_A = BASE_DIR / "Results" / "A_L2A_original"
OUTPUT_B = BASE_DIR / "Results" / "B_L2A_geometric"

OUTPUT_A.mkdir(parents=True, exist_ok=True)
OUTPUT_B.mkdir(parents=True, exist_ok=True)

# Bilateral denoising
REFLECTANCE_SCALE = 10000.0
SIGMA_COLOR = 0.1
SIGMA_SPATIAL = 2


# ==========================================
# 2. INPUT FILES
# ==========================================

green_original = ORIGINAL_DIR / f"{SCENE_ID}_green.tif"
nir_original = ORIGINAL_DIR / f"{SCENE_ID}_nir.tif"

green_corrected = (
    CORRECTED_DIR /
    f"{SCENE_ID}_green_geometric_corrected.tif"
)

nir_corrected = (
    CORRECTED_DIR /
    f"{SCENE_ID}_nir_geometric_corrected.tif"
)

files = [
    green_original,
    nir_original,
    green_corrected,
    nir_corrected
]

for path in files:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")


# ==========================================
# 3. READ AND CHECK RASTERS
# ==========================================

with rasterio.open(green_original) as gs, \
     rasterio.open(nir_original) as ns, \
     rasterio.open(green_corrected) as gcs, \
     rasterio.open(nir_corrected) as ncs:

    if gs.crs != ns.crs or gs.crs != gcs.crs or gs.crs != ncs.crs:
        raise ValueError("The four rasters do not share the same CRS.")

    if not (
        gs.width == ns.width == gcs.width == ncs.width
        and gs.height == ns.height == gcs.height == ncs.height
    ):
        raise ValueError("Raster dimensions do not match.")

    if not gs.transform.almost_equals(ns.transform):
        raise ValueError("Original Green and NIR are not aligned.")

    if not gcs.transform.almost_equals(ncs.transform):
        raise ValueError("Corrected Green and NIR are not aligned.")

    green = gs.read(1).astype(np.float32)
    nir = ns.read(1).astype(np.float32)

    green_corr = gcs.read(1)
    nir_corr = ncs.read(1)

    # The geometric correction changes only the georeferencing.
    if not np.array_equal(green, green_corr):
        raise ValueError("Green pixel values changed unexpectedly.")

    if not np.array_equal(nir, nir_corr):
        raise ValueError("NIR pixel values changed unexpectedly.")

    # Joint valid-data mask
    valid = (
        (gs.dataset_mask() > 0)
        & (ns.dataset_mask() > 0)
        & np.isfinite(green)
        & np.isfinite(nir)
    )

    if not np.any(valid):
        raise ValueError("No valid pixels found.")

    # ==========================================
    # 4. NORMALIZE REFLECTANCE
    # ==========================================

    green_ref = green / REFLECTANCE_SCALE
    nir_ref = nir / REFLECTANCE_SCALE

    # Fill NoData only for the filtering operation.
    # These pixels will remain NoData in the final NDWI.
    def fill_invalid_nearest(data, mask):
        indices = distance_transform_edt(
            ~mask,
            return_distances=False,
            return_indices=True
        )
        return data[tuple(indices)]

    green_filled = fill_invalid_nearest(green_ref, valid)
    nir_filled = fill_invalid_nearest(nir_ref, valid)

    # ==========================================
    # 5. BILATERAL DENOISING
    # ==========================================

    green_filtered = denoise_bilateral(
        green_filled,
        sigma_color=SIGMA_COLOR,
        sigma_spatial=SIGMA_SPATIAL,
        channel_axis=None
    )

    nir_filtered = denoise_bilateral(
        nir_filled,
        sigma_color=SIGMA_COLOR,
        sigma_spatial=SIGMA_SPATIAL,
        channel_axis=None
    )

    # ==========================================
    # 6. CALCULATE NDWI
    # ==========================================

    denominator = green_filtered + nir_filtered

    valid_ndwi = valid & (np.abs(denominator) > 1e-8)

    ndwi = np.full(
        green.shape,
        -9999.0,
        dtype=np.float32
    )

    ndwi[valid_ndwi] = (
        green_filtered[valid_ndwi]
        - nir_filtered[valid_ndwi]
    ) / denominator[valid_ndwi]

    # ==========================================
    # 7. SAVE ORIGINAL AND CORRECTED NDWI
    # ==========================================

    profile = gs.profile.copy()

    profile.update(
        dtype="float32",
        count=1,
        nodata=-9999.0,
        compress="lzw"
    )

    output_original = OUTPUT_A / "NDWI.tif"
    output_corrected = OUTPUT_B / "NDWI.tif"

    # A: Original L2A
    profile["transform"] = gs.transform

    with rasterio.open(output_original, "w", **profile) as dst:
        dst.write(ndwi, 1)
        dst.update_tags(
            SCENARIO="A_L2A_original",
            DENOISING="bilateral"
        )

    # B: Geometrically corrected L2A
    profile["transform"] = gcs.transform

    with rasterio.open(output_corrected, "w", **profile) as dst:
        dst.write(ndwi, 1)
        dst.update_tags(
            SCENARIO="B_L2A_geometric",
            DENOISING="bilateral"
        )

    print("========================================")
    print("L2A NDWI PROCESSING COMPLETED")
    print("========================================")
    print(f"Valid NDWI pixels: {np.count_nonzero(valid_ndwi)}")
    print(f"NDWI minimum: {ndwi[valid_ndwi].min():.4f}")
    print(f"NDWI maximum: {ndwi[valid_ndwi].max():.4f}")
    print(f"NDWI mean: {ndwi[valid_ndwi].mean():.4f}")
    print(f"\nA saved: {output_original}")
    print(f"B saved: {output_corrected}")
