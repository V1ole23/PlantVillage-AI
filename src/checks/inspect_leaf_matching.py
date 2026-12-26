from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

MAP_FILE = BASE_DIR / "PlantVillage" / "leaf_grouping" / "leaf-map.json"
TRAIN_FILE = BASE_DIR / "PlantVillage" / "splits" / "color_train.txt"
TEST_FILE = BASE_DIR / "PlantVillage" / "splits" / "color_test.txt"

with open(MAP_FILE, "r", encoding="utf-8") as file:
    leaf_map = json.load(file)


def get_leaf_id(relative_path):
    path = Path(relative_path)
    class_name = path.parent.name

    # Ambil bagian nama file setelah tanda ___
    image_identifier = path.name.replace("_final_masked", "")

    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]

    image_identifier = image_identifier.split("copy")[0]
    image_identifier = Path(image_identifier).stem.strip()

    lookup_key = image_identifier.lower()

    suggestions = leaf_map.get(lookup_key)

    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0], True

        for suggestion in suggestions:
            if class_name in suggestion:
                return suggestion, True

    # Penanda jika gambar tidak ditemukan di leaf map
    return f"fallback_{lookup_key}", False


def process_split(file_path):
    leaf_ids = set()
    matched = 0
    unmatched = 0

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            relative_path = line.strip()

            if not relative_path:
                continue

            leaf_id, is_matched = get_leaf_id(relative_path)
            leaf_ids.add(leaf_id)

            if is_matched:
                matched += 1
            else:
                unmatched += 1

    return leaf_ids, matched, unmatched


train_ids, train_matched, train_unmatched = process_split(TRAIN_FILE)
test_ids, test_matched, test_unmatched = process_split(TEST_FILE)

# Pisahkan ID asli dan fallback
train_real = {x for x in train_ids if not x.startswith("fallback_")}
test_real = {x for x in test_ids if not x.startswith("fallback_")}

train_fallback = {x for x in train_ids if x.startswith("fallback_")}
test_fallback = {x for x in test_ids if x.startswith("fallback_")}

real_overlap = train_real.intersection(test_real)
fallback_overlap = train_fallback.intersection(test_fallback)

print("===== PEMERIKSAAN LEAF ID =====")
print("Training ID asli :", len(train_real))
print("Testing ID asli  :", len(test_real))

print("\n===== HASIL OVERLAP =====")
print("Overlap ID asli     :", len(real_overlap))
print("Overlap fallback    :", len(fallback_overlap))

if real_overlap:
    print("\nContoh overlap ID asli:")
    for leaf_id in list(real_overlap)[:10]:
        print(leaf_id)
else:
    print("\nTidak ditemukan overlap pada ID asli.")

if fallback_overlap:
    print("\nContoh overlap fallback:")
    for leaf_id in list(fallback_overlap)[:10]:
        print(leaf_id)

        print("\n===== DETAIL 49 FALLBACK OVERLAP =====")

fallback_details = []

for split_name, file_path in [
    ("TRAIN", TRAIN_FILE),
    ("TEST", TEST_FILE)
]:
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            relative_path = line.strip()

            if not relative_path:
                continue

            leaf_id, is_matched = get_leaf_id(relative_path)

            if not is_matched and leaf_id in fallback_overlap:
                fallback_details.append((split_name, relative_path, leaf_id))

for split_name, path, leaf_id in fallback_details[:30]:
    print(f"{split_name}: {path}")
    print(f"Fallback ID: {leaf_id}")
    print("-" * 40)