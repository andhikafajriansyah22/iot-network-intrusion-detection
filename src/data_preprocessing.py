import os
import numpy as np
import pandas as pd

# ==========================================
# Konfigurasi Folder
# ==========================================

DATA_PATH = "data/raw"
OUTPUT_PATH = "data/processed"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ==========================================
# Daftar Dataset
# ==========================================

csv_files = [
    "Merged01.csv",
    "Merged02.csv",
    "Merged03.csv"
]

# ==========================================
# Membaca Dataset
# ==========================================

dataframes = []

print("=" * 50)
print("MEMBACA DATASET")
print("=" * 50)

for file in csv_files:

    file_path = os.path.join(DATA_PATH, file)

    if not os.path.exists(file_path):
        print(f"File tidak ditemukan : {file}")
        continue

    print(f"Membaca {file}...")

    df = pd.read_csv(file_path)

    print(f"Ukuran dataset : {df.shape}")

    dataframes.append(df)

# ==========================================
# Menggabungkan Dataset
# ==========================================

print("\nMenggabungkan dataset...")

dataset = pd.concat(dataframes, ignore_index=True)

print("Jumlah data awal :", dataset.shape)

# ==========================================
# Membersihkan Data
# ==========================================

print("\nMembersihkan data...")

# Mengganti nilai infinity menjadi NaN
dataset.replace([np.inf, -np.inf], np.nan, inplace=True)

# Menghapus nilai kosong
dataset.dropna(inplace=True)

# Menghapus data duplikat
dataset.drop_duplicates(inplace=True)

# ==========================================
# Menghapus nilai terlalu besar
# ==========================================

numeric_columns = dataset.select_dtypes(include=[np.number]).columns

max_float32 = np.finfo(np.float32).max

for col in numeric_columns:

    dataset = dataset[
        np.abs(dataset[col]) < max_float32
    ]

print("Jumlah data setelah cleaning :", dataset.shape)

# ==========================================
# Reset Index
# ==========================================

dataset.reset_index(drop=True, inplace=True)

# ==========================================
# Simpan Dataset
# ==========================================

output_file = os.path.join(
    OUTPUT_PATH,
    "processed_dataset.csv"
)

dataset.to_csv(
    output_file,
    index=False
)

print("\n======================================")
print("Dataset berhasil diproses")
print(f"Lokasi : {output_file}")
print("======================================")