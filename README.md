# IoT Intrusion Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green)
![Random Forest](https://img.shields.io/badge/Model-Random%20Forest-success)
![IoT Security](https://img.shields.io/badge/Domain-IoT%20Security-red)

---

# Overview

This project presents a comprehensive Machine Learning-based Intrusion Detection System (IDS) for Internet of Things (IoT) networks using the **CICIoT2023** dataset.

Unlike a basic machine learning implementation, this repository demonstrates an end-to-end machine learning workflow including data preprocessing, model training, hyperparameter optimization, feature engineering, explainable AI, and extensive experimental analysis.

The project aims not only to achieve high classification accuracy but also to investigate how different machine learning techniques contribute to building an effective and interpretable IoT intrusion detection system.

---

# Research Question

> **How effective is a Random Forest classifier in detecting multi-class IoT cyber attacks on the CICIoT2023 dataset, and which network traffic features contribute the most to the classification process?**

---

# Project Features

- Data preprocessing
- Feature engineering
- Random Forest training
- Multi-class intrusion detection
- Model comparison
- Hyperparameter tuning using GridSearchCV
- Cross-validation
- Feature importance analysis
- Feature selection experiments
- SHAP Explainability (Explainable AI)
- Confusion Matrix visualization
- Classification Report
- Prediction generation
- Automatic result visualization
- Complete experiment documentation

---

# Dataset

**Dataset**

CICIoT2023

The dataset contains network traffic collected from IoT environments consisting of both benign and malicious traffic.

The original dataset is not included in this repository because of its large size.

---

# Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Joblib

---

# Project Structure

```text
IoT-Intrusion-Detection-ML/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── Methodology.md
│   ├── Experiment.md
│   ├── Results.md
│   ├── Discussion.md
│   ├── paper.md
│   └── report.md
│
├── experiments/
│   ├── feature_selection_experiment.py
│   ├── hyperparameter_tuning.py
│   ├── model_comparison.py
│   └── cross_validation.py
│
├── models/
│   └── random_forest_model.pkl
│
├── notebooks/
│
├── results/
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   ├── feature_selection_accuracy.png
│   ├── feature_selection_results.csv
│   ├── model_comparison.png
│   ├── shap_summary.png
│   ├── shap_bar.png
│   └── prediction_result.csv
│
├── src/
│   ├── train_model.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── shap_explainability.py
│   └── compare_models.py
│
├── README.md
├── requirements.txt
└── main.py
```

---

# Machine Learning Workflow

```text
CICIoT2023 Dataset
        │
        ▼
Data Preprocessing
        │
        ▼
Train / Test Split
        │
        ▼
Random Forest Training
        │
        ▼
Model Comparison
        │
        ▼
Cross Validation
        │
        ▼
Hyperparameter Tuning
        │
        ▼
Feature Importance
        │
        ▼
Feature Selection
        │
        ▼
SHAP Explainability
        │
        ▼
Model Evaluation
        │
        ▼
Prediction
```

---

# Evaluation Metrics

The model is evaluated using multiple performance metrics.

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report
- Cross Validation
- Feature Importance
- SHAP Explainability

---

# Experiments

The following experiments have been completed.

| Experiment | Status |
|------------|--------|
| Random Forest Training | ✅ |
| Model Comparison | ✅ |
| Cross Validation | ✅ |
| Hyperparameter Tuning | ✅ |
| Feature Importance | ✅ |
| Feature Selection | ✅ |
| SHAP Explainability | ✅ |
| Final Evaluation | ✅ |

---

# Experimental Results

## Overall Performance

| Metric | Value |
|---------|--------|
| Accuracy | **76.83%** |
| Precision | **0.77** |
| Recall | **0.77** |
| F1-score | **0.76** |

---

## Feature Selection

The feature selection experiment evaluates different feature subsets.

| Selected Features | Accuracy |
|------------------|---------:|
|10|0.593|
|15|0.673|
|20|0.745|
|25|0.752|
|30|0.756|
|35|0.755|
|39|0.756|

Best Result:

**39 Features**

Accuracy:

**75.66%**

---

# Visual Results

## Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

---

## Feature Selection

![Feature Selection](results/feature_selection_accuracy.png)

---

## SHAP Summary

![SHAP Summary](results/shap_summary.png)

---

# Discussion

The experimental results demonstrate that Random Forest provides a strong baseline model for IoT intrusion detection.

Feature selection experiments indicate that classification accuracy improves significantly as additional informative features are included. After approximately 30 selected features, the performance begins to converge, suggesting that most predictive information has already been captured.

SHAP Explainability further confirms that several network traffic attributes contribute substantially to the model's prediction process, improving model transparency and interpretability.

---

# Documentation

Additional project documentation is available inside the **docs** directory.

- Methodology
- Experiments
- Results
- Discussion
- Paper Draft
- Technical Report

---

# Installation

Clone repository

```bash
git clone https://github.com/andhikafajriansyah22/IoT-Intrusion-Detection-ML.git

cd IoT-Intrusion-Detection-ML
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Run Project

Preprocessing

```bash
python src/data_preprocessing.py
```

Train model

```bash
python src/train_model.py
```

Evaluate

```bash
python src/evaluate.py
```

Model comparison

```bash
python src/compare_models.py
```

Hyperparameter tuning

```bash
python experiments/hyperparameter_tuning.py
```

Feature selection

```bash
python experiments/feature_selection_experiment.py
```

SHAP Explainability

```bash
python src/shap_explainability.py
```

Prediction

```bash
python src/predict.py
```

---

# Future Work

Potential future improvements include:

- XGBoost
- LightGBM
- CatBoost
- Deep Learning
- Federated Learning
- Graph Neural Networks
- Transformer-based Intrusion Detection
- Online Learning
- Real-Time Intrusion Detection System
- Cloud-based IDS

---

# References

- CICIoT2023 Dataset
- Scikit-learn Documentation
- SHAP Documentation
- Pandas Documentation
- NumPy Documentation

---

# Author

**Andhika Fajriansyah**

Machine Learning • Artificial Intelligence • IoT Security

---

If you find this repository useful, consider giving it a ⭐ on GitHub.