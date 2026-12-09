
from pathlib import Path
import json
import csv
import xml.etree.ElementTree as ET

from pystac_client import Client
import rasterio


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

OUTPUT_DIR = BASE_DIR / "Data" / "Metadata"

L1C_XML = (
    OUTPUT_DIR / "L1C" / "product_metadata.xml"
)

L2A_DIR = (
    PROJECT_DIR / "data" / "images_mt_1"
)

GEOJSON_PATH = (
    PROJECT_DIR
    / "data"
    / "Map_geojson"
    / "Castelldefels_map.geojson"
)

STAC_URL = "https://earth-search.aws.element84.com/v1"

DATE_RANGE = (
    "2026-11-27T00:00:00Z/"
    "2026-11-27T23:59:59Z"
)

SCENARIOS = {
    "L1C": {
        "collection": "sentinel-2-l1c",
        "scene_id": "S2B_31TDF_20261127_0_L1C"
    },
    "L2A": {
        "collection": "sentinel-2-l2a",
        "scene_id": "S2B_31TDF_20261127_0_L2A"
    }
}

BANDS = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B08": "nir"
}

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. GENERAL FUNCTIONS
# ==========================================

def local_name(tag):

    return tag.split("}")[-1]


def safe_float(value):

    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def find_scene(client, collection, scene_id):

    search = client.search(
        collections=[collection],
        datetime=DATE_RANGE,
        ids=[scene_id]
    )

    for item in search.items():

        if item.id == scene_id:
            return item

    raise RuntimeError(
        f"Scene not found: {scene_id}"
    )


# ==========================================
# 3. READ L1C XML METADATA
# ==========================================

def extract_l1c_parameters():

    print("\n========================================")
    print("READING L1C PRODUCT METADATA")
    print("========================================")

    if not L1C_XML.exists():

        raise FileNotFoundError(
            f"L1C XML not found: {L1C_XML}"
        )

    root = ET.parse(L1C_XML).getroot()

    quantification = None
    processing_baseline = None
    offsets = {}

    for element in root.iter():

        tag = local_name(element.tag)

        text = (
            element.text.strip()
            if element.text
            else ""
        )

        if tag == "QUANTIFICATION_VALUE":

            value = safe_float(text)

            if value is not None:
                quantification = value

        elif tag == "PROCESSING_BASELINE":

            processing_baseline = text

        elif tag == "RADIO_ADD_OFFSET":

            band_id = element.attrib.get("band_id")

            value = safe_float(text)

            if band_id is not None and value is not None:

                offsets[band_id] = value

    if quantification is None:

        raise ValueError(
            "L1C QUANTIFICATION_VALUE not found."
        )

    rows = []

    for band_number, band in enumerate(
        ["B01", "B02", "B03", "B04", "B05",
         "B06", "B07", "B08", "B8A", "B09",
         "B10", "B11", "B12"]
    ):

        offset = offsets.get(str(band_number))

        if band not in BANDS:
            continue

        rows.append({
            "level": "L1C",
            "scene_id": SCENARIOS["L1C"]["scene_id"],
            "processing_baseline": processing_baseline,
            "band": band,
            "quantification_value": quantification,
            "scale": 1.0 / quantification,
            "offset_dn": offset,
            "physical_offset": (
                offset / quantification
                if offset is not None
                else None
            ),
            "offset_applied_to_stored_data": False,
            "source": "Product XML"
        })

        print(
            f"{band}: Q={quantification}, "
            f"RADIO_ADD_OFFSET={offset}"
        )

    print("L1C extraction completed.")

    return rows


# ==========================================
# 4. INSPECT LOCAL L2A RASTERS
# ==========================================

def inspect_local_l2a(band):

    asset_name = BANDS[band]

    path = (
        L2A_DIR
        / f"S2B_31TDF_20261127_0_L2A_{asset_name}.tif"
    )

    if not path.exists():

        print(
            f"WARNING: Local L2A file not found: {path}"
        )

        return {}

    with rasterio.open(path) as src:

        information = {
            "filename": path.name,
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "raster_scale": src.scales[0],
            "raster_offset": src.offsets[0],
            "tags": src.tags()
        }

    print("\nLocal raster:", path.name)
    print("CRS:", information["crs"])
    print(
        "Dimensions:",
        information["width"],
        "x",
        information["height"]
    )
    print("GeoTIFF scale:", information["raster_scale"])
    print("GeoTIFF offset:", information["raster_offset"])

    return information


# ==========================================
# 5. READ L2A STAC METADATA
# ==========================================

def extract_l2a_parameters(client):

    print("\n========================================")
    print("INSPECTING L2A STAC METADATA")
    print("========================================")

    item = find_scene(
        client,
        SCENARIOS["L2A"]["collection"],
        SCENARIOS["L2A"]["scene_id"]
    )

    print("Scene:", item.id)
    print("Date:", item.datetime)

    # Read relevant item-level properties
    relevant_properties = {}

    for key, value in item.properties.items():

        if any(
            term in key.lower()
            for term in [
                "boa",
                "baseline",
                "offset",
                "quantification",
                "processing"
            ]
        ):

            relevant_properties[key] = value

            print(f"{key}: {value}")

    # Store complete metadata snapshot
    snapshot = {
        "scene_id": item.id,
        "datetime": str(item.datetime),
        "properties": dict(item.properties),
        "assets": {}
    }

    rows = []

    for band, asset_name in BANDS.items():

        print("\n----------------------------------------")
        print(f"INSPECTING {band}")
        print("----------------------------------------")

        asset = item.assets.get(asset_name)

        if asset is None:

            raise RuntimeError(
                f"Missing STAC asset: {asset_name}"
            )

        extra_fields = dict(asset.extra_fields)

        raster_bands = extra_fields.get(
            "raster:bands",
            []
        )

        if not raster_bands:

            raise ValueError(
                f"No raster:bands metadata for {band}"
            )

        if len(raster_bands) != 1:

            raise ValueError(
                f"Expected one raster band for {band}, "
                f"found {len(raster_bands)}"
            )

        raster_metadata = raster_bands[0]

        scale = safe_float(
            raster_metadata.get("scale")
        )

        offset = safe_float(
            raster_metadata.get("offset")
        )

        nodata = raster_metadata.get("nodata")

        data_type = raster_metadata.get("data_type")

        spatial_resolution = raster_metadata.get(
            "spatial_resolution"
        )

        print("Asset URL:", asset.href)
        print("Data type:", data_type)
        print("NoData:", nodata)
        print("Spatial resolution:", spatial_resolution)
        print("STAC scale:", scale)
        print("STAC offset:", offset)

        # Inspect actual local GeoTIFF
        local_info = inspect_local_l2a(band)

        snapshot["assets"][asset_name] = {
            "href": asset.href,
            "extra_fields": extra_fields,
            "local_raster": local_info
        }

        # Do not assume that STAC offset must
        # be applied to the stored COG pixels.
        rows.append({
            "level": "L2A",
            "scene_id": item.id,
            "processing_baseline": item.properties.get(
                "s2:processing_baseline"
            ),
            "band": band,
            "quantification_value": (
                1.0 / scale if scale else None
            ),
            "scale": scale,
            "offset_dn": None,
            "physical_offset": offset,
            "offset_applied_to_stored_data": (
                item.properties.get(
                    "earthsearch:boa_offset_applied"
                )
            ),
            "stac_nodata": nodata,
            "stac_data_type": data_type,
            "spatial_resolution": spatial_resolution,
            "local_geotiff_scale": local_info.get(
                "raster_scale"
            ),
            "local_geotiff_offset": local_info.get(
                "raster_offset"
            ),
            "source": "Earth Search STAC COG metadata"
        })

    # Save the full original STAC information
    snapshot_path = (
        OUTPUT_DIR / "L2A" / "L2A_STAC_metadata.json"
    )

    snapshot_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        snapshot_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            snapshot,
            file,
            indent=4,
            default=str
        )

    print("\nL2A metadata snapshot saved:")
    print(snapshot_path)

    return rows


# ==========================================
# 6. MAIN
# ==========================================

def main():

    print("Connecting to Earth Search...")

    client = Client.open(
        STAC_URL
    )

    # L1C
    l1c_rows = extract_l1c_parameters()

    # L2A
    l2a_rows = extract_l2a_parameters(
        client
    )

    all_rows = l1c_rows + l2a_rows

    # Save combined CSV
    output_csv = (
        OUTPUT_DIR / "radiometric_parameters.csv"
    )

    fieldnames = sorted({
        key
        for row in all_rows
        for key in row.keys()
    })

    with open(
        output_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # Final summary
    print("\n========================================")
    print("RADIOMETRIC METADATA INSPECTION COMPLETE")
    print("========================================")

    print("\nL1C parameters and L2A STAC metadata saved:")
    print(output_csv)

    print(
        "\nIMPORTANT: L2A scale/offset metadata "
        "has been recorded but not applied."
    )

    print(
        "The offset application status must be "
        "verified before calculating BOA reflectance."
    )


if __name__ == "__main__":
    main()
