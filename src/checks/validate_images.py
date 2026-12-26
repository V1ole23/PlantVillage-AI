from pathlib import Path
from collections import Counter
from PIL import Image, UnidentifiedImageError
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "PlantVillage" / "raw" / "color"
OUTPUT_DIR = BASE_DIR / "results" / "metrics"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def validate_images():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_files = [
        file
        for file in DATA_DIR.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    results = []
    format_counts = Counter()
    dimension_counts = Counter()
    invalid_images = []

    print(f"Total gambar ditemukan: {len(image_files)}")
    print("Memulai validasi gambar...\n")

    for image_path in tqdm(image_files, desc="Validating images"):
        class_name = image_path.parent.name

        try:
            with Image.open(image_path) as img:
                img.verify()

            # Buka kembali untuk membaca informasi gambar
            with Image.open(image_path) as img:
                image_format = img.format
                width, height = img.size
                mode = img.mode

            format_counts[image_format] += 1
            dimension_counts[f"{width}x{height}"] += 1

            results.append({
                "filename": image_path.name,
                "class": class_name,
                "format": image_format,
                "width": width,
                "height": height,
                "mode": mode,
                "status": "valid"
            })

        except (OSError, ValueError, UnidentifiedImageError) as error:
            invalid_images.append({
                "filename": image_path.name,
                "class": class_name,
                "error": str(error)
            })

            results.append({
                "filename": image_path.name,
                "class": class_name,
                "format": None,
                "width": None,
                "height": None,
                "mode": None,
                "status": "invalid"
            })

    # Simpan laporan gambar
    df = pd.DataFrame(results)
    df.to_csv(
        OUTPUT_DIR / "image_validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Simpan laporan gambar rusak
    invalid_df = pd.DataFrame(invalid_images)
    invalid_df.to_csv(
        OUTPUT_DIR / "invalid_images.csv",
        index=False,
        encoding="utf-8-sig"
    )

    valid_count = len(results) - len(invalid_images)

    print("\n===== HASIL VALIDASI =====")
    print(f"Total gambar  : {len(image_files)}")
    print(f"Gambar valid  : {valid_count}")
    print(f"Gambar rusak  : {len(invalid_images)}")

    print("\n===== FORMAT GAMBAR =====")
    for image_format, count in format_counts.items():
        print(f"{image_format}: {count}")

    print("\n===== DIMENSI GAMBAR =====")
    for dimension, count in dimension_counts.most_common():
        print(f"{dimension}: {count}")

    print("\nLaporan tersimpan di:", OUTPUT_DIR)


if __name__ == "__main__":
    validate_images()
