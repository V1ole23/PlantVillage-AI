from src.data.preprocessing import (
    load_split,
    get_class_names,
    create_dataset,
    TRAIN_FILE,
    TEST_FILE
)


# 1. MEMBACA DATASET

train_paths, train_labels = load_split(TRAIN_FILE)
test_paths, test_labels = load_split(TEST_FILE)

print("===== JUMLAH DATA =====")
print("Training :", len(train_paths))
print("Testing  :", len(test_paths))


# 2. MEMBACA NAMA KELAS

class_names = get_class_names()

print("\n===== INFORMASI KELAS =====")
print("Jumlah kelas :", len(class_names))
print("Contoh kelas :", class_names[:5])


# 3. MEMBUAT DATASET

train_dataset = create_dataset(
    train_paths[:32],
    train_labels[:32],
    class_names,
    batch_size=32,
    shuffle=False
)

# Ambil satu batch untuk pengujian
images, labels = next(iter(train_dataset))


# 4. MEMERIKSA HASIL PREPROCESSING

print("\n===== HASIL PREPROCESSING =====")
print("Bentuk batch gambar :", images.shape)
print("Bentuk batch label  :", labels.shape)
print("Tipe data gambar    :", images.dtype)
print("Nilai piksel minimum:", float(images.numpy().min()))
print("Nilai piksel maksimum:", float(images.numpy().max()))

print("\nLabel numerik :", labels.numpy())
print("Nama kelas pertama:", class_names[int(labels[0].numpy())])