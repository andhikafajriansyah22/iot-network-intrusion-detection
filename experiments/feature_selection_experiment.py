import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

DATASET_PATH = "data/processed/processed_dataset.csv"

dataset = pd.read_csv(DATASET_PATH)

print("Original Dataset :", dataset.shape)

# ============================================================
# GUNAKAN SAMPEL AGAR EKSPERIMEN LEBIH CEPAT
# ============================================================

SAMPLE_SIZE = 250000

if len(dataset) > SAMPLE_SIZE:
    dataset = dataset.sample(
        n=SAMPLE_SIZE,
        random_state=42
    )

print("Experiment Dataset :", dataset.shape)

# ============================================================
# TARGET COLUMN
# ============================================================

target = "Label"

X = dataset.drop(columns=[target])
y = dataset[target]

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Random Forest Model...")

MODEL_PATH = "models/random_forest_model.pkl"

model = joblib.load(MODEL_PATH)

print("Model Loaded.")

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\nTop 10 Important Features\n")
print(importance.head(10))

os.makedirs("results", exist_ok=True)

importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

# ============================================================
# FEATURE SELECTION EXPERIMENT
# ============================================================

feature_counts = [10, 15, 20, 25, 30, 35, 39]

results = []

for n in feature_counts:

    print("\n" + "=" * 60)
    print(f"Training Top-{n} Features")
    print("=" * 60)

    selected_features = importance["Feature"][:n].tolist()

    X_selected = X[selected_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X_selected,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    prediction = rf.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print(f"Accuracy : {accuracy:.6f}")

    results.append({
        "Top Features": n,
        "Accuracy": accuracy
    })

# ============================================================
# SAVE RESULT
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/feature_selection_results.csv",
    index=False
)

print("\nResults CSV saved.")

# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(8,5))

plt.plot(
    results_df["Top Features"],
    results_df["Accuracy"],
    marker="o",
    linewidth=2
)

plt.title("Feature Selection Experiment")
plt.xlabel("Number of Selected Features")
plt.ylabel("Accuracy")
plt.grid(True)

plt.savefig(
    "results/feature_selection_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# SUMMARY
# ============================================================

print("\n================ FINAL RESULT ================")

print(results_df)

best = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\nBest Configuration")
print(f"Top Features : {best['Top Features']}")
print(f"Accuracy     : {best['Accuracy']:.6f}")

print("\nExperiment Finished.")