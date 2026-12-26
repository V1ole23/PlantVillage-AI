from pathlib import Path
from collections import defaultdict
import json

BASE_DIR = Path(__file__).resolve().parent.parent

MAP_FILE = BASE_DIR / "PlantVillage" / "leaf_grouping" / "leaf-map.json"

SPLITS = {
    "TRAIN": BASE_DIR / "PlantVillage" / "splits" / "color_train.txt",
    "TEST": BASE_DIR / "PlantVillage" / "splits" / "color_test.txt",
}

with open(MAP_FILE, "r", encoding="utf-8") as file:
    leaf_map = json.load(file)


def get_leaf_id(relative_path):
    path = Path(relative_path)
    class_name = path.parent.name

    identifier = path.name

    if "___" in identifier:
        identifier = identifier.split("___")[-1]

    identifier = identifier.split("copy")[0]
    identifier = Path(identifier).stem.strip().lower()

    suggestions = leaf_map.get(identifier)

    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0], True

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion, True

    return f"fallback_{identifier}", False


groups = defaultdict(lambda: {"TRAIN": [], "TEST": []})

for split_name, file_path in SPLITS.items():
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            path = line.strip()

            if not path:
                continue

            leaf_id, matched = get_leaf_id(path)

            if not matched:
                groups[leaf_id][split_name].append(path)


overlaps = {
    key: value
    for key, value in groups.items()
    if value["TRAIN"] and value["TEST"]
}

print("===== HASIL PEMERIKSAAN FALLBACK =====")
print("Jumlah fallback overlap:", len(overlaps))

print("\n===== MAKSIMAL 10 CONTOH =====")

for key, value in list(overlaps.items())[:10]:
    print(f"{key} | Train: {len(value['TRAIN'])} | Test: {len(value['TEST'])}")

print("\n===== TOTAL GAMBAR =====")
print("Training:", sum(len(x["TRAIN"]) for x in overlaps.values()))
print("Testing :", sum(len(x["TEST"]) for x in overlaps.values()))