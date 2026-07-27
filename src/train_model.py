import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================
# Membaca dataset
# ==========================
print("Membaca dataset...")

df = pd.read_csv("data/processed/processed_dataset.csv")

# ==========================
# Memisahkan fitur dan label
# ==========================
X = df.drop("Label", axis=1)
y = df["Label"]

print("Jumlah data :", X.shape)
print("Jumlah kelas :", y.nunique())

# ==========================
# Split data
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training :", X_train.shape)
print("Testing :", X_test.shape)

# ==========================
# Training Model
# ==========================
print("Training Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==========================
# Evaluasi Awal
# ==========================
pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print(f"Akurasi : {acc:.4f}")

# ==========================
# Simpan Model
# ==========================
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("================================")
print("Model berhasil disimpan")
print("models/random_forest_model.pkl")
print("================================")