import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# Lokasi File
# ==========================================

DATA_PATH = "data/processed/processed_dataset.csv"
MODEL_PATH = "models/random_forest_model.pkl"
RESULT_PATH = "results"

os.makedirs(RESULT_PATH, exist_ok=True)

# ==========================================
# Membaca Dataset
# ==========================================

print("Membaca dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop("Label", axis=1)
y = df["Label"]

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# Load Model
# ==========================================

print("Memuat model...")

model = joblib.load(MODEL_PATH)

# ==========================================
# Prediksi
# ==========================================

print("Melakukan prediksi...")

y_pred = model.predict(X_test)

# ==========================================
# Evaluasi
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print(f"Akurasi : {accuracy:.4f}")
print("=" * 50)

report = classification_report(y_test, y_pred)

print(report)

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix :")
print(cm)

# ==========================================
# Simpan Classification Report
# ==========================================

with open(
    os.path.join(RESULT_PATH, "classification_report.txt"),
    "w"
) as f:

    f.write(f"Accuracy : {accuracy:.4f}\n\n")
    f.write(report)

# ==========================================
# Simpan Confusion Matrix CSV
# ==========================================

pd.DataFrame(cm).to_csv(
    os.path.join(
        RESULT_PATH,
        "confusion_matrix.csv"
    ),
    index=False
)

# ==========================================
# Simpan Confusion Matrix PNG
# ==========================================

plt.figure(figsize=(14, 12))

plt.imshow(cm, interpolation="nearest")

plt.title("Confusion Matrix")

plt.colorbar()

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULT_PATH,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# Selesai
# ==========================================

print("=" * 50)
print("Hasil evaluasi berhasil disimpan")
print(f"Folder : {RESULT_PATH}/")
print("=" * 50)