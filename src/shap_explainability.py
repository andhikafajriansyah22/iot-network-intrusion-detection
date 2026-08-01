import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# Load Model
# ==========================================

print("=" * 60)
print("Loading Model...")
print("=" * 60)

MODEL_PATH = "models/random_forest_best.pkl"

if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "models/random_forest_model.pkl"

model = joblib.load(MODEL_PATH)

print("Model Loaded.")

# ==========================================
# Load Dataset
# ==========================================

print("\nLoading Dataset...")

DATA_PATH = "data/processed/processed_dataset.csv"

dataset = pd.read_csv(DATA_PATH)

print(dataset.shape)

# ==========================================
# Cari Label
# ==========================================

possible_labels = [
    "label",
    "Label",
    "Attack",
    "Attack_type",
    "Class"
]

label_column = None

for col in possible_labels:
    if col in dataset.columns:
        label_column = col
        break

if label_column is None:
    label_column = dataset.columns[-1]

print("Target :", label_column)

X = dataset.drop(columns=[label_column])

# ==========================================
# Ambil sebagian data
# ==========================================

X_sample = X.sample(1000, random_state=42)

print("Sample Shape :", X_sample.shape)

# ==========================================
# SHAP
# ==========================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

print("Done.")

# ==========================================
# Plot Summary
# ==========================================

print("Saving Summary Plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.savefig(
    "results/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# Plot Bar
# ==========================================

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False
)

plt.savefig(
    "results/shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSHAP selesai.")

print("File disimpan:")

print("results/shap_summary.png")

print("results/shap_bar.png")