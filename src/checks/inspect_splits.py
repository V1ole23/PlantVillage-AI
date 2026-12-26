from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "PlantVillage" / "splits"

train_file = SPLIT_DIR / "color_train.txt"
test_file = SPLIT_DIR / "color_test.txt"

# Membaca daftar gambar
train_data = [
    line.strip()
    for line in train_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

test_data = [
    line.strip()
    for line in test_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

# Menampilkan jumlah data
print("===== PEMERIKSAAN DATA SPLIT =====")
print(f"Jumlah data training : {len(train_data)}")
print(f"Jumlah data testing  : {len(test_data)}")
print(f"Total data split     : {len(train_data) + len(test_data)}")

# Menampilkan contoh isi file
print("\n===== CONTOH DATA TRAINING =====")
for item in train_data[:5]:
    print(item)

print("\n===== CONTOH DATA TESTING =====")
for item in test_data[:5]:
    print(item)

# Memeriksa data yang muncul di kedua kelompok
overlap = set(train_data) & set(test_data)

print("\n===== PEMERIKSAAN DUPLIKASI =====")
print(f"Data yang muncul di train dan test: {len(overlap)}")
