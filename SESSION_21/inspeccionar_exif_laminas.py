
from pathlib import Path
from PIL import Image, ExifTags
import csv

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PHOTOS_DIR = BASE_DIR / "Data" / "Calibration_photos"

PHOTOS = {
    "dark": PHOTOS_DIR / "dark_sheet.webp.jpg",
    "bright": PHOTOS_DIR / "bright_sheet.webp.jpg"
}

OUTPUT_CSV = PHOTOS_DIR / "photo_exif.csv"

IMPORTANT_TAGS = [
    "Make",
    "Model",
    "DateTime",
    "DateTimeOriginal",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "PhotographicSensitivity",
    "ExposureBiasValue",
    "MeteringMode",
    "Flash",
    "WhiteBalance",
    "ColorSpace",
    "FocalLength",
    "LensModel",
    "Orientation"
]


# ==========================================
# 2. EXIF EXTRACTION
# ==========================================

def extract_exif(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with Image.open(path) as image:

        exif = image.getexif()

        metadata = {}

        # Main EXIF information
        for tag_id, value in exif.items():

            tag_name = ExifTags.TAGS.get(
                tag_id, str(tag_id)
            )

            metadata[tag_name] = str(value)

        # Nested EXIF information
        try:
            exif_ifd = exif.get_ifd(
                ExifTags.IFD.Exif
            )

            for tag_id, value in exif_ifd.items():

                tag_name = ExifTags.TAGS.get(
                    tag_id, str(tag_id)
                )

                metadata[tag_name] = str(value)

        except (AttributeError, KeyError, TypeError):
            pass

    return metadata


# ==========================================
# 3. MAIN
# ==========================================

def main():

    results = []

    for name, path in PHOTOS.items():

        print("\n========================================")
        print(f"{name.upper()} PHOTOGRAPH")
        print("========================================")

        metadata = extract_exif(path)

        row = {
            "sheet": name,
            "filename": path.name
        }

        for tag in IMPORTANT_TAGS:

            value = metadata.get(tag, "NOT AVAILABLE")

            print(f"{tag}: {value}")

            row[tag] = value

        results.append(row)

    # Save results
    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========================================")
    print("EXIF ANALYSIS COMPLETED")
    print("========================================")

    print("Saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
