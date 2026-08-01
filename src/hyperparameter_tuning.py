import os
import time
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

# =====================================================
# Load Dataset
# =====================================================

print("=" * 60)
print("Loading dataset...")
print("=" * 60)

dataset = pd.read_csv("data/processed/processed_dataset.csv")

print("Dataset shape :", dataset.shape)

# =====================================================
# Cari kolom target
# =====================================================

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

# =====================================================
# Split Feature dan Label
# =====================================================

X = dataset.drop(columns=[label_column])

y = dataset[label_column]

# Encode label bila masih string

if y.dtype == object:

    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()

    y = encoder.fit_transform(y)

# =====================================================
# Train Test Split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)

print("\nTrain :", X_train.shape)
print("Test  :", X_test.shape)

# =====================================================
# Random Forest
# =====================================================

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

# =====================================================
# Hyperparameter
# =====================================================

param_grid = {

    "n_estimators": [100, 200, 300],

    "max_depth": [
        10,
        20,
        30,
        None
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ],

    "max_features": [
        "sqrt",
        "log2"
    ]

}

# =====================================================
# Random Search
# =====================================================

print("\nMulai Hyperparameter Tuning...")
print("Proses ini mungkin memerlukan beberapa menit...")

start = time.time()

search = RandomizedSearchCV(

    estimator=rf,

    param_distributions=param_grid,

    n_iter=5,

    cv=3,

    scoring="accuracy",

    verbose=2,

    random_state=42,

    n_jobs=-1

)

search.fit(X_train, y_train)

end = time.time()

# =====================================================
# Hasil Terbaik
# =====================================================

print("\n" + "=" * 60)
print("BEST PARAMETERS")
print("=" * 60)

print(search.best_params_)

print("\nBest Cross Validation Accuracy :")

print(search.best_score_)

# =====================================================
# Evaluasi Test Set
# =====================================================

best_model = search.best_estimator_

prediction = best_model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nTest Accuracy :", accuracy)

# =====================================================
# Simpan Model
# =====================================================

os.makedirs("models", exist_ok=True)

joblib.dump(

    best_model,

    "models/random_forest_best.pkl"

)

print("\nModel berhasil disimpan.")

# =====================================================
# Simpan Hasil
# =====================================================

result = pd.DataFrame({

    "Best Accuracy": [accuracy],

    "Best CV Score": [search.best_score_],

    "Best Parameters": [str(search.best_params_)]

})

os.makedirs("results", exist_ok=True)

result.to_csv(

    "results/hyperparameter_result.csv",

    index=False

)

print("\nResult berhasil disimpan.")

# =====================================================
# Waktu
# =====================================================

print("\nTotal waktu : %.2f menit" % ((end - start) / 60))

print("\nSelesai.")