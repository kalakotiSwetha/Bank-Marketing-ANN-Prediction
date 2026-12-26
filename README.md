# Bank Marketing Campaign Prediction Using ANN

## Project Overview
This project uses an Artificial Neural Network (ANN) to predict whether a bank customer will subscribe to a term deposit based on customer information and previous marketing campaign details.

The project includes a machine learning workflow and an interactive Streamlit web application for making predictions.

## Problem Statement
Banks conduct marketing campaigns to encourage customers to subscribe to term deposits. Contacting every customer can be time-consuming and costly.

This project aims to predict which customers are more likely to subscribe, helping banks make better marketing decisions.

## Dataset
- Dataset: Bank Marketing Dataset
- Training records: 45,211 (before preprocessing)
- Input features: 16
- Target variable: `y`
- Prediction classes:
  - `yes` – Customer subscribes
  - `no` – Customer does not subscribe

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Joblib

## Project Workflow
1. Data loading and understanding
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Categorical feature encoding
5. Train-validation split
6. Numerical feature scaling
7. ANN model development
8. Model training and experimentation
9. Model evaluation
10. Model saving
11. Streamlit application development

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 80.95% |
| Testing Accuracy | 79.43% |

The model was evaluated using precision, recall, F1-score, and accuracy.

## Streamlit Application

The interactive application allows users to:
- Enter customer details.
- Select customer and campaign categories.
- Predict the possibility of term deposit subscription.
- View the prediction probability.

## Project Structure

```text
Bank-Marketing-ANN-Prediction/
│
├── app.py
├── Bank_Marketing_Simple.py
├── ann_model.keras
├── best_model.keras
├── scaler.pkl
├── columns.pkl
├── train.csv
├── test.csv
├── requirements.txt
├── README.md
├── HOW_TO_RUN.txt
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/kalakotiSwetha/Bank-Marketing-ANN-Prediction.git
```

### 2. Open the project folder

```bash
cd Bank-Marketing-ANN-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## Conclusion

This project demonstrates how Artificial Neural Networks can be applied to a real-world banking problem. It combines data preprocessing, deep learning, model evaluation, and Streamlit deployment into an end-to-end prediction application.
