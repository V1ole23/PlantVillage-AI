from pathlib import Path
from collections import defaultdict
import hashlib
import json

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "PlantVillage"

MAP_FILE = DATA_DIR / "leaf_grouping" / "leaf-map.json"

SPLITS = {
    "TRAIN": DATA_DIR / "splits" / "color_train.txt",
    "TEST": DATA_DIR / "splits" / "color_test.txt",
}

with open(MAP_FILE, encoding="utf-8") as f:
    leaf_map = json.load(f)


def get_leaf_id(relative_path):
    name = Path(relative_path).name.split("___")[-1]
    name = name.split("copy")[0]
    key = Path(name).stem.strip().lower()

    if key in leaf_map:
        return None

    return f"fallback_{key}"


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


groups = defaultdict(lambda: {"TRAIN": [], "TEST": []})

for split, file_path in SPLITS.items():
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            relative = line.strip()

            if not relative:
                continue

            leaf_id = get_leaf_id(relative)

            if leaf_id:
                groups[leaf_id][split].append(relative)


overlaps = {
    key: value for key, value in groups.items()
    if value["TRAIN"] and value["TEST"]
}

identical_pairs = []

for leaf_id, items in overlaps.items():
    for train_path in items["TRAIN"]:
        for test_path in items["TEST"]:
            train_hash = file_hash(DATA_DIR / train_path)
            test_hash = file_hash(DATA_DIR / test_path)

            if train_hash == test_hash:
                identical_pairs.append({
                    "id": leaf_id,
                    "train": train_path,
                    "test": test_path
                })

print("===== GAMBAR IDENTIK ANTAR SPLIT =====")
print("Jumlah pasangan:", len(identical_pairs))

for i, pair in enumerate(identical_pairs, 1):
    print(f"\nPasangan {i}")
    print("ID      :", pair["id"])
    print("TRAIN   :", pair["train"])
    print("TEST    :", pair["test"])