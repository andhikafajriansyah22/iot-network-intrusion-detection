import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ===========================================
# Load Dataset
# ===========================================

print("Loading dataset...")

dataset = pd.read_csv("data/processed/processed_dataset.csv")

print(dataset.shape)

# ===========================================
# Cari kolom target
# ===========================================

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

y = dataset[label_column]

# ===========================================
# Encode Label
# ===========================================

if y.dtype == object:

    encoder = LabelEncoder()

    y = encoder.fit_transform(y)

# ===========================================
# Model
# ===========================================

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42,

    n_jobs=-1

)

# ===========================================
# Cross Validation
# ===========================================

cv = StratifiedKFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)

print("\nRunning 5-Fold Cross Validation...\n")

scores = cross_val_score(

    model,

    X,

    y,

    cv=cv,

    scoring="accuracy",

    n_jobs=-1

)

# ===========================================
# Result
# ===========================================

print("Accuracy tiap Fold")

for i, score in enumerate(scores):

    print(f"Fold {i+1}: {score:.4f}")

print("\nMean Accuracy :", scores.mean())

print("Std Accuracy  :", scores.std())

# ===========================================
# Save Result
# ===========================================

result = pd.DataFrame({

    "Fold": [1,2,3,4,5],

    "Accuracy": scores

})

result.to_csv(

    "results/cross_validation_results.csv",

    index=False

)

print("\nHasil disimpan ke results/cross_validation_results.csv")