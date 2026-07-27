import pandas as pd
import joblib
import os

# ==========================================
# Lokasi model
# ==========================================
MODEL_PATH = "models/random_forest_model.pkl"

# ==========================================
# Lokasi dataset
# ==========================================
DATA_PATH = "data/processed/processed_dataset.csv"

# ==========================================
# Folder hasil prediksi
# ==========================================
OUTPUT_FOLDER = "results"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ==========================================
# Memuat model
# ==========================================
print("Memuat model...")

model = joblib.load(MODEL_PATH)

print("Model berhasil dimuat.")

# ==========================================
# Membaca dataset
# ==========================================
print("Membaca dataset...")

df = pd.read_csv(DATA_PATH)

print("Jumlah data :", df.shape)

# ==========================================
# Memisahkan fitur dan label
# ==========================================
X = df.drop("Label", axis=1)
y = df["Label"]

# ==========================================
# Mengambil contoh data
# ==========================================
sample = X.head(10)

print("Melakukan prediksi...")

prediction = model.predict(sample)

# ==========================================
# Menampilkan hasil prediksi
# ==========================================
hasil = sample.copy()

hasil["Label Asli"] = y.head(10).values
hasil["Hasil Prediksi"] = prediction

print("=" * 50)
print(hasil[["Label Asli", "Hasil Prediksi"]])
print("=" * 50)

# ==========================================
# Menyimpan hasil
# ==========================================
hasil.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "prediction_result.csv"
    ),
    index=False
)

print("Hasil prediksi berhasil disimpan")
print("Lokasi : results/prediction_result.csv")