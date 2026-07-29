# IoT Network Intrusion Detection using Random Forest

## Overview

This project implements a Machine Learning-based Intrusion Detection System (IDS) for Internet of Things (IoT) networks using the Random Forest algorithm.

The system classifies network traffic into multiple attack categories and benign traffic using network flow features extracted from the CICIoT2023 dataset.

The project demonstrates a complete machine learning workflow, including data preprocessing, model training, evaluation, visualization, and prediction.

---

## Research Question

**How effective is a Random Forest classifier in detecting multi-class IoT cyber attacks on the CICIoT2023 dataset, and which attack categories remain challenging for a traditional machine learning model?**

---

## Features

- Data preprocessing
- Feature preparation
- Random Forest model training
- Multi-class network attack classification
- Model evaluation
- Confusion matrix visualization
- Prediction generation
- Save evaluation and prediction results

---

## Dataset

**Dataset Used**

- CICIoT2023 Dataset

The original dataset is not included in this repository because of its large file size.

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

## Project Structure

```text
iot-network-intrusion-detection/
│
├── data/
│   └── processed/
│
├── models/
│   └── random_forest_model.pkl
│
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   └── prediction_result.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
│
├── README.md
├── requirements.txt
├── main.py
└── .gitignore
```

---

## Workflow

```text
Raw Dataset
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Preparation
      │
      ▼
Train Random Forest Model
      │
      ▼
Model Evaluation
      │
      ▼
Confusion Matrix Visualization
      │
      ▼
Prediction
```

---

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification Report
- Confusion Matrix

---

## Experimental Results

The trained Random Forest model was evaluated on the CICIoT2023 dataset.

| Metric | Value |
|---------|-------|
| Accuracy | **76.83%** |
| Weighted Precision | **0.77** |
| Weighted Recall | **0.77** |
| Weighted F1-score | **0.76** |

The complete evaluation report is available in the `results` directory.

---

## Confusion Matrix

The following figure shows the confusion matrix generated during model evaluation.

![Confusion Matrix](results/confusion_matrix.png)

---

## Discussion

The Random Forest model achieved an overall accuracy of **76.83%** on the CICIoT2023 dataset.

Several attack categories, particularly high-volume DDoS and Mirai traffic, were classified with high precision and recall.

However, some minority attack classes, including **XSS**, **SQL Injection**, and **Uploading Attack**, achieved relatively low performance. This is likely influenced by class imbalance and the limited number of training samples for those attack categories.

These results indicate that Random Forest provides a strong baseline for IoT intrusion detection while highlighting opportunities for future improvement.

---

## How to Run

### Clone the repository

```bash
git clone https://github.com/andhikafajriansyah22/iot-network-intrusion-detection.git
cd iot-network-intrusion-detection
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run data preprocessing

```bash
python src/data_preprocessing.py
```

### Train the model

```bash
python src/train_model.py
```

### Evaluate the model

```bash
python src/evaluate.py
```

### Generate predictions

```bash
python src/predict.py
```

---

## Future Work

Possible future improvements include:

- Hyperparameter optimization
- Feature selection
- Cross-validation
- Comparison with other machine learning algorithms (e.g., XGBoost, LightGBM)
- Explainable AI (SHAP)
- Real-time IoT intrusion detection
- Deep learning-based intrusion detection models

---

## References

- CICIoT2023 Dataset
- Scikit-learn Documentation
- Matplotlib Documentation

---

## Author

**Andhika Fajriansyah**

Machine Learning • Artificial Intelligence • IoT Security