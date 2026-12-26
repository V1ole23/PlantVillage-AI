# Cek Dataset PlantVillage
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from zipfile import ZipFile
from collections import Counter

# Lokasi proyek
BASE_DIR = Path(__file__).resolve().parent.parent

# Lokasi dataset ZIP
ZIP_PATH = BASE_DIR / "PlantVillage" / "data.zip"

# Ekstensi gambar yang akan dihitung
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def inspect_dataset():
    class_counts = Counter()
    total_images = 0

    print("Memeriksa dataset PlantVillage...")
    
    with ZipFile(ZIP_PATH, "r") as zip_file:
        for file_info in zip_file.infolist():
            path = Path(file_info.filename)

            # Hanya mengambil gambar dari folder raw/color
            if (
                path.parts[:2] == ("raw", "color")
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ):
                # Nama folder merupakan label kelas
                if len(path.parts) >= 4:
                    class_name = path.parts[2]
                    class_counts[class_name] += 1
                    total_images += 1

    print("\n===== HASIL PEMERIKSAAN DATASET =====")
    print(f"Total gambar : {total_images}")
    print(f"Jumlah kelas : {len(class_counts)}")

    print("\n===== DISTRIBUSI GAMBAR PER KELAS =====")

    for class_name, count in sorted(class_counts.items()):
        print(f"{class_name:<60} {count:>6}")

    print("\nPemeriksaan selesai.")

        # Membuat DataFrame
    df = pd.DataFrame(
        class_counts.items(),
        columns=["Class", "Image_Count"]
    )

    df = df.sort_values("Image_Count", ascending=False)

    # Menentukan folder output
    metrics_dir = BASE_DIR / "results" / "metrics"
    plots_dir = BASE_DIR / "results" / "plots"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Menyimpan CSV
    csv_path = metrics_dir / "class_distribution.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Membuat grafik
    plt.figure(figsize=(14, 12))
    plt.barh(df["Class"], df["Image_Count"])
    plt.xlabel("Number of Images")
    plt.ylabel("Plant Disease Classes")
    plt.title("PlantVillage RGB Dataset - Class Distribution")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    # Menyimpan grafik
    plot_path = plots_dir / "class_distribution.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("\nOutput berhasil disimpan:")
    print(f"CSV   : {csv_path}")
    print(f"Graph : {plot_path}")


if __name__ == "__main__":
    inspect_dataset()
