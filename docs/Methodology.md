# Methodology

## Overview

This project proposes a machine learning-based approach for detecting IoT network intrusions using the CICIoT2023 dataset. The overall workflow consists of data preprocessing, feature engineering, model training, hyperparameter tuning, feature selection, model evaluation, and explainability analysis.

---

## Workflow

The complete workflow of the proposed system consists of the following steps:

1. Load the processed dataset.
2. Perform data preprocessing.
3. Split the dataset into training and testing sets.
4. Train a Random Forest classifier.
5. Optimize model hyperparameters.
6. Perform feature importance analysis.
7. Conduct feature selection experiments.
8. Evaluate model performance.
9. Explain model predictions using SHAP.

---

## Dataset

The experiments use the processed CICIoT2023 dataset for IoT intrusion detection.

The dataset contains network traffic records represented by multiple numerical features describing packet characteristics and communication behavior. Each record is labeled as either normal traffic or malicious traffic.

---

## Data Preprocessing

The following preprocessing steps are applied before training:

- Loading the processed dataset
- Separating features and target labels
- Handling categorical labels
- Preparing feature matrices for machine learning
- Splitting the dataset into training and testing sets

The dataset is divided using an 80:20 train-test ratio while preserving class distribution through stratified sampling.

---

## Machine Learning Model

The primary classification algorithm used in this project is the Random Forest Classifier.

The model was selected because it provides:

- High classification performance
- Robustness against noisy data
- Built-in feature importance estimation
- Good generalization ability
- Easy interpretability

The implementation uses the Scikit-learn library.

---

## Hyperparameter Tuning

Hyperparameter tuning is performed to improve the classification performance of the Random Forest model.

Several parameter combinations are evaluated to determine the optimal configuration before conducting the final experiments.

---

## Feature Importance Analysis

After training the Random Forest model, feature importance values are extracted using the built-in feature importance mechanism.

The importance scores are ranked from highest to lowest to identify the most influential features for intrusion detection.

---

## Feature Selection Experiment

Feature selection experiments evaluate the impact of reducing the number of input features.

The following feature subsets are investigated:

- Top 10 features
- Top 15 features
- Top 20 features
- Top 25 features
- Top 30 features
- Top 35 features
- All 39 features

Each subset is used to train a new Random Forest classifier, and the resulting classification accuracy is recorded.

---

## Model Evaluation

Model performance is evaluated using several metrics, including:

- Accuracy
- Confusion Matrix
- Classification Report

The best-performing configuration is selected for the final model.

---

## Explainable Artificial Intelligence (XAI)

To improve model transparency, SHAP (SHapley Additive exPlanations) is used to explain feature contributions.

SHAP provides both global and local explanations of the trained Random Forest model, helping identify which features contribute most to intrusion detection decisions.

---

## Software Environment

The implementation is developed using:

- Python
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- SHAP
- Joblib

The experiments are conducted in Visual Studio Code on Windows.