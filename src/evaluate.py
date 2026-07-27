import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# Lokasi file
# ==========================================

DATA_PATH = "data/processed/processed_dataset.csv"
MODEL_PATH = "models/random_forest_model.pkl"
RESULT_PATH = "results"

os.makedirs(RESULT_PATH, exist_ok=True)

# ==========================================
# Membaca dataset
# ==========================================

print("Membaca dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop("Label", axis=1)
y = df["Label"]

# ==========================================
# Split dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# Load model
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

print("=" * 40)
print(f"Akurasi : {accuracy:.4f}")
print("=" * 40)

report = classification_report(y_test, y_pred)

print(report)

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix :")
print(cm)

# ==========================================
# Simpan hasil evaluasi
# ==========================================

with open(
    os.path.join(RESULT_PATH, "classification_report.txt"),
    "w"
) as f:

    f.write("Accuracy : {:.4f}\n\n".format(accuracy))
    f.write(report)

pd.DataFrame(cm).to_csv(
    os.path.join(
        RESULT_PATH,
        "confusion_matrix.csv"
    ),
    index=False
)

print("=" * 40)
print("Hasil evaluasi berhasil disimpan")
print("Folder : results/")
print("=" * 40)