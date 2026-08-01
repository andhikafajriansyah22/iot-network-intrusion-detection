import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# =====================================================
# Load Dataset
# =====================================================

print("Loading dataset...")

dataset = pd.read_csv("data/processed/processed_dataset.csv")

print("Dataset shape:", dataset.shape)

# =====================================================
# Cari kolom label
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

print("Target column :", label_column)

# =====================================================
# Pisahkan feature dan label
# =====================================================

X = dataset.drop(columns=[label_column])
y = dataset[label_column]

# =====================================================
# Encode label menjadi angka
# =====================================================

encoder = LabelEncoder()
y = encoder.fit_transform(y)

print("Jumlah kelas :", len(encoder.classes_))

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

# =====================================================
# Models
# =====================================================

models = {

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

    "XGBoost":
        XGBClassifier(

            objective="multi:softmax",

            num_class=len(encoder.classes_),

            eval_metric="mlogloss",

            random_state=42,

            n_estimators=100,

            tree_method="hist",

            verbosity=0
        ),

    "LightGBM":
        LGBMClassifier(

            random_state=42,

            n_estimators=100
        )

}

# =====================================================
# Training
# =====================================================

results = {}

for name, model in models.items():

    print("=" * 50)
    print(f"Training {name}...")

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    results[name] = accuracy

    print(f"Accuracy : {accuracy:.4f}")

# =====================================================
# Tampilkan hasil
# =====================================================

result_df = pd.DataFrame({

    "Model": list(results.keys()),
    "Accuracy": list(results.values())

})

print("\nFinal Result")
print(result_df)

# =====================================================
# Save CSV
# =====================================================

result_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# =====================================================
# Plot
# =====================================================

plt.figure(figsize=(8,5))

plt.bar(
    result_df["Model"],
    result_df["Accuracy"]
)

plt.title("Model Comparison")

plt.ylabel("Accuracy")

plt.ylim(0,1)

for i, value in enumerate(result_df["Accuracy"]):
    plt.text(
        i,
        value + 0.01,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison selesai.")
print("CSV  : results/model_comparison.csv")
print("Plot : results/model_comparison.png")