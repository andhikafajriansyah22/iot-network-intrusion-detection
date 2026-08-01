import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# Lokasi file
# ==========================================================

MODEL_PATH = "models/random_forest_model.pkl"
DATA_PATH = "data/processed/processed_dataset.csv"
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)

# ==========================================================
# Memuat model
# ==========================================================

print("Memuat model...")

model = joblib.load(MODEL_PATH)

print("Model berhasil dimuat.")

# ==========================================================
# Membaca dataset
# ==========================================================

print("Membaca dataset...")

dataset = pd.read_csv(DATA_PATH)

print("Dataset berhasil dimuat.")
print("Ukuran dataset :", dataset.shape)

# ==========================================================
# Mencari kolom label secara otomatis
# ==========================================================

possible_targets = [
    "label",
    "Label",
    "Attack",
    "attack",
    "Attack_type",
    "attack_type",
    "Class",
    "class",
    "Target",
    "target"
]

target_column = None

for col in possible_targets:
    if col in dataset.columns:
        target_column = col
        break

if target_column is None:
    print("\nDaftar kolom dataset:\n")
    print(dataset.columns.tolist())
    raise Exception(
        "Kolom target tidak ditemukan. Silakan lihat daftar kolom di atas."
    )

print(f"\nKolom target ditemukan : {target_column}")

# ==========================================================
# Mengambil nama feature
# ==========================================================

feature_names = dataset.drop(columns=[target_column]).columns

print(f"Jumlah feature : {len(feature_names)}")

# ==========================================================
# Mengambil nilai Feature Importance
# ==========================================================

importances = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Feature Importance\n")
print(feature_importance.head(10))

# ==========================================================
# Simpan CSV
# ==========================================================

feature_importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

# ==========================================================
# Visualisasi
# ==========================================================

plt.figure(figsize=(10,6))

top10 = feature_importance.head(10)

plt.barh(
    top10["Feature"],
    top10["Importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Top 10 Feature Importance (Random Forest)")

plt.tight_layout()

plt.savefig(
    "results/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature Importance berhasil disimpan.")
print("CSV  : results/feature_importance.csv")
print("Gambar : results/feature_importance.png")