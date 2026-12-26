from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "PlantVillage" / "raw" / "color"
OUTPUT_DIR = BASE_DIR / "results" / "plots"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def visualize_samples():
    random.seed(42)

    class_dirs = sorted(
        folder for folder in DATA_DIR.iterdir()
        if folder.is_dir()
    )

    selected_classes = random.sample(
        class_dirs,
        min(12, len(class_dirs))
    )

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    for ax, class_dir in zip(axes, selected_classes):
        images = [
            file for file in class_dir.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        image_path = random.choice(images)

        with Image.open(image_path) as img:
            ax.imshow(img.convert("RGB"))

        ax.set_title(
            class_dir.name.replace("___", "\n"),
            fontsize=8
        )
        ax.axis("off")

    plt.suptitle(
        "PlantVillage Dataset - Sample Images",
        fontsize=16
    )
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "sample_images.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Visualisasi disimpan di: {output_path}")


if __name__ == "__main__":
    visualize_samples()