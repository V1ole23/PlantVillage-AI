from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent
MAP_FILE = BASE_DIR / "PlantVillage" / "leaf_grouping" / "leaf-map.json"

# Membaca file JSON
with open(MAP_FILE, "r", encoding="utf-8") as file:
    leaf_map = json.load(file)

print("===== INFORMASI LEAF MAP =====")
print("Tipe data:", type(leaf_map).__name__)

if isinstance(leaf_map, dict):
    print("Jumlah entri:", len(leaf_map))

    print("\n===== 5 CONTOH DATA =====")
    for i, (key, value) in enumerate(leaf_map.items()):
        if i == 5:
            break

        print(f"Key   : {key}")
        print(f"Value : {value}")
        print("-" * 40)

elif isinstance(leaf_map, list):
    print("Jumlah entri:", len(leaf_map))

    print("\n===== 5 CONTOH DATA =====")
    for item in leaf_map[:5]:
        print(item)

else:
    print("Format JSON perlu diperiksa lebih lanjut.")
