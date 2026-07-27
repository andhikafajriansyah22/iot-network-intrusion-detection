# IoT Network Intrusion Detection using Random Forest

## Overview

This project implements a machine learning-based Intrusion Detection System (IDS) for Internet of Things (IoT) networks using the Random Forest algorithm.

The system classifies network traffic based on features extracted from the CICIoT2023 dataset. The project includes the complete machine learning workflow, from data preprocessing to model training, evaluation, and prediction.

---

## Features

- Data preprocessing
- Random Forest model training
- Model evaluation
- Network traffic prediction
- Save evaluation and prediction results

---

## Dataset

Dataset used:

- CICIoT2023

The dataset is not included in this repository because of its large file size.

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## Project Structure

```text
iot-network-intrusion-detection/
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
│
├── data/
│
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   └── prediction_result.csv
│
├── README.md
├── requirements.txt
├── main.py
└── .gitignore
```

---

## Workflow

1. Data preprocessing
2. Train Random Forest model
3. Evaluate model performance
4. Predict network traffic labels
5. Save prediction results

---

## Evaluation

The trained model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification Report
- Confusion Matrix

The evaluation outputs are stored in the `results/` directory.

---

## How to Run

Clone the repository

```bash
git clone https://github.com/andhikafajriansyah22/iot-network-intrusion-detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run preprocessing

```bash
python src/data_preprocessing.py
```

Train the model

```bash
python src/train_model.py
```

Evaluate the model

```bash
python src/evaluate.py
```

Generate predictions

```bash
python src/predict.py
```

---

## Future Work

Possible improvements include:

- Compare multiple machine learning algorithms
- Hyperparameter optimization
- Deep learning-based intrusion detection
- Real-time intrusion detection
- Explainable AI for model interpretation

---

## Author

**Andhika Fajriansyah**

Machine Learning • Artificial Intelligence • IoT Security
