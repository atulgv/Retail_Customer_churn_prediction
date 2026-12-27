# 🛍️ Retail Customer Churn Prediction Using Machine Learning

## Project Overview

Customer churn is a significant challenge for businesses that rely on recurring customer relationships. Retaining existing customers is essential for maintaining revenue, improving customer satisfaction, and reducing customer acquisition costs.

This project uses machine learning to predict whether a customer is likely to discontinue services based on demographic information, service subscriptions, billing details, and customer behavior.

An interactive web application was developed using **Streamlit** to allow users to enter customer details and receive churn predictions.

> **Dataset note:** Although the project is named Retail Customer Churn Prediction, its dataset describes **telecom customers**, with features such as `InternetService`, `PhoneService`, and `StreamingTV`.

---

## Problem Statement

Businesses often struggle to identify customers who are likely to discontinue their services. Without early identification, organizations may lose valuable customers and miss opportunities to improve customer retention.

The objective is to identify customers at risk of churning to support informed retention decisions.

## Project Objectives

- Analyze customer demographic and service information.
- Perform exploratory data analysis (EDA).
- Identify factors associated with churn.
- Preprocess categorical and numerical features.
- Train and evaluate classification algorithms.
- Reduce overfitting through hyperparameter adjustments.
- Evaluate performance using classification metrics.
- Develop an interactive Streamlit application.
- Predict customer churn probabilities.

## Dataset Description

The dataset contains **7,043 customer records and 21 original columns**, including the target variable.

### Customer Demographic Features

| Feature | Description |
|---|---|
| `customerID` | Unique customer identifier |
| `gender` | Customer gender |
| `SeniorCitizen` | Whether the customer is a senior citizen |
| `Partner` | Whether the customer has a partner |
| `Dependents` | Whether the customer has dependents |
| `tenure` | Number of months the customer has been subscribed |

### Service Features

| Feature | Description |
|---|---|
| `PhoneService` | Whether the customer has phone service |
| `MultipleLines` | Whether the customer has multiple phone lines |
| `InternetService` | Type of internet service |
| `OnlineSecurity` | Whether online security is enabled |
| `OnlineBackup` | Whether online backup is enabled |
| `DeviceProtection` | Whether device protection is enabled |
| `TechSupport` | Whether technical support is enabled |
| `StreamingTV` | Whether streaming TV is enabled |
| `StreamingMovies` | Whether streaming movies are enabled |

### Billing Features

| Feature | Description |
|---|---|
| `Contract` | Customer contract type |
| `PaperlessBilling` | Whether paperless billing is enabled |
| `PaymentMethod` | Customer payment method |
| `MonthlyCharges` | Monthly subscription charges |
| `TotalCharges` | Total charges incurred by the customer |

### Target Variable

`Churn` is the binary target variable:
- **0:** Customer stays.
- **1:** Customer leaves.

## Technologies Used

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit
- **Development tools:** Jupyter Notebook, Git, GitHub, VS Code

## Project Workflow

### 1. Data Preprocessing

- Removed `customerID`.
- Converted `TotalCharges` to numerical format.
- Encoded binary categorical variables.
- Applied one-hot encoding to categorical features.
- Separated independent features and the target variable.
- Split the dataset into training and testing sets.
- Applied feature scaling where required.

After preprocessing, the dataset contained **31 columns including `Churn`**, giving **30 input features**.

### 2. Exploratory Data Analysis

Areas of analysis include:
- Churn and tenure distributions
- Monthly and total charges
- Contract types and payment methods
- Internet service types
- Customer demographics and service subscriptions

### 3. Model Training

Random Forest was used for customer churn classification.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
```

#### Initial Model Performance

| Metric | Score |
|---|---:|
| Training Accuracy | 99.11% |
| Testing Accuracy | 78.07% |

The initial model showed significant overfitting.

## Hyperparameter Optimization

Tree complexity was reduced using the following settings:

```python
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42
)
```

### Updated Model Performance

| Metric | Before Optimization | After Optimization |
|---|---:|---:|
| Training Accuracy | 99.11% | 82.41% |
| Testing Accuracy | 78.07% | **80.41%** |
| Train-Test Gap | 21.04 percentage points | **2.00 percentage points** |

### Key Observations

- Testing accuracy increased by approximately **2.34 percentage points**.
- The train-test gap decreased substantially.
- Limiting tree complexity helped reduce overfitting.
- The updated model generalized better on the held-out test set.

## Model Evaluation

Useful evaluation metrics include accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC. Recall and F1-score for the churn class are particularly important because high overall accuracy can hide missed churners.

```python
from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

## Streamlit Web Application

The interactive Streamlit application allows users to enter customer information and receive a churn prediction with an estimated probability.

### Application Features

- Enter demographic information and subscription services.
- Choose contract and payment methods.
- Enter monthly and total charges.
- Automatically preprocess input features.
- Predict churn and display estimated probability.

### User Inputs

1. Gender
2. Senior Citizen Status
3. Partner Status
4. Dependents
5. Tenure
6. Phone Service
7. Multiple Lines
8. Internet Service
9. Online Security
10. Online Backup
11. Device Protection
12. Tech Support
13. Streaming TV
14. Streaming Movies
15. Contract Type
16. Paperless Billing
17. Payment Method
18. Monthly Charges
19. Total Charges

### Prediction Output

- **Customer Likely to Stay:** The model predicts the customer is unlikely to discontinue services.
- **Customer Likely to Churn:** The model predicts the customer may discontinue services.
- **Churn Probability:** The model's estimated probability of churn.

## Project Structure

```text
Retail_Customer_Churn_Prediction/
│
├── app.py
├── churn_model.pkl
├── feature_columns.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
└── notebooks/
    └── retail_customer_churn_prediction.ipynb
```

> `scaler.pkl` is needed only if the deployed model was trained with scaled features.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/atulgv/Retail_Customer_Churn_Prediction.git
```

> Replace this URL if your actual repository name differs.

### 2. Navigate to the Project Directory

```bash
cd Retail_Customer_Churn_Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will normally open at `http://localhost:8501`.

## Business Applications

- Identify customers at risk of leaving.
- Prioritize customer retention efforts.
- Improve engagement strategies.
- Understand customer service preferences.
- Support data-driven retention decisions.

Predictions are decision-support information, not certainty about future behavior.

## Future Improvements

- Compare additional classification algorithms.
- Implement cross-validation and hyperparameter search.
- Add SHAP explanations.
- Enable batch prediction through CSV uploads.
- Develop an analytics dashboard.
- Deploy to Streamlit Community Cloud.
- Monitor performance over time.

## Author

**Atul Gaurav**  
GitHub: [atulgv](https://github.com/atulgv)

## Support

If you find this project useful, consider giving the repository a ⭐ star!
