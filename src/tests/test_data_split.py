from src.data.preprocessing import (
    load_split,
    split_train_validation,
    TRAIN_FILE,
    TEST_FILE
)


# 1. Membaca data
train_paths, train_labels = load_split(TRAIN_FILE)
test_paths, test_labels = load_split(TEST_FILE)


# 2. Membagi training dan validation
(
    train_paths_final,
    train_labels_final,
    validation_paths,
    validation_labels
) = split_train_validation(
    train_paths,
    train_labels
)


# 3. Menampilkan hasil
print("===== HASIL PEMBAGIAN DATA =====")
print("Training   :", len(train_paths_final))
print("Validation :", len(validation_paths))
print("Testing    :", len(test_paths))


# 4. Memeriksa jumlah kelas
print("\n===== JUMLAH KELAS =====")
print("Training   :", len(set(train_labels_final)))
print("Validation :", len(set(validation_labels)))
print("Testing    :", len(set(test_labels)))


# 5. Memeriksa overlap
train_set = set(train_paths_final)
validation_set = set(validation_paths)
test_set = set(test_paths)

print("\n===== PEMERIKSAAN OVERLAP =====")
print("Training - Validation :", len(train_set & validation_set))
print("Training - Testing    :", len(train_set & test_set))
print("Validation - Testing  :", len(validation_set & test_set))
