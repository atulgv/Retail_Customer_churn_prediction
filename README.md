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
- Train and evaluate Logistic Regression, Decision Tree, SVC, KNN, Naive Bayes, and Random Forest.
- Compare classification models and select the best-performing approach.
- Evaluate performance using classification metrics.
- Develop an interactive Streamlit application.
- Predict customer churn probabilities.

## Dataset Description

The dataset was downloaded from [Github](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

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

### 3. Model Training and Comparison

The project began with **Logistic Regression** as the baseline classifier. Additional algorithms were then trained and compared:

1. Logistic Regression
2. Decision Tree Classifier
3. Support Vector Classifier (SVC)
4. K-Nearest Neighbors (KNN)
5. Naive Bayes
6. Random Forest Classifier

After comparing the models, **Logistic Regression was selected as the best-performing model** in this project. Its exact evaluation scores should be added from the final experiment results rather than inferred from another classifier.

### Model Comparison

| Model | Outcome |
|---|---|
| **Logistic Regression** | **Best-performing model; selected for deployment** |
| Decision Tree | Evaluated |
| SVC | Evaluated |
| KNN | Evaluated |
| Naive Bayes | Evaluated |
| Random Forest | Evaluated |

> Add the actual accuracy, precision, recall, F1-score and ROC-AUC values from the notebook when available. The previously reported Random Forest accuracy figures do not describe the selected Logistic Regression model.

## Model Evaluation

Classification models should be compared on the same held-out test split or using consistent cross-validation. Useful metrics include:

- Accuracy
- Precision
- Recall, especially for customers who churn
- F1-score
- Confusion matrix
- ROC-AUC

Accuracy alone can be misleading when the classes are imbalanced. The chosen model should be assessed for its ability to identify customers who actually leave.

Example evaluation code for the final model:

```python
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
```

> `X_test_scaled` assumes the final Logistic Regression model was fitted on scaled training features. If the model was trained through a preprocessing pipeline, pass raw `X_test` to that pipeline instead. The Streamlit app must use the **same fitted preprocessing** as training.

## Final Model Selection

**Logistic Regression** was chosen after evaluating all six algorithms. The final trained model and its fitted preprocessing components should be saved for consistent Streamlit inference. Do not substitute Random Forest artifacts when deploying the selected Logistic Regression model.

## Streamlit Web Application

The interactive Streamlit application allows users to enter customer information and receive a churn prediction with an estimated probability.

### Application Features

- Enter demographic information and subscription services.
- Choose contract and payment methods.
- Enter monthly and total charges.
- Automatically preprocess input features.
- Predict churn with the selected Logistic Regression model and display estimated probability.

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
├── churn_model.pkl  # selected Logistic Regression model
├── feature_columns.pkl
├── scaler.pkl  # fitted scaler, if used
├── requirements.txt
├── README.md
│
└── notebooks/
    └── churn_prediction.ipynb
```

> Save the selected Logistic Regression model as `churn_model.pkl`. Include `scaler.pkl` only if scaling was fitted separately, and reuse that exact scaler during inference.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/atulgv/Retail_Customer_churn_prediction.git
```

> Replace this URL if your actual repository name differs.

### 2. Navigate to the Project Directory

```bash
cd Retail_Customer_churn_prediction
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

- Explore additional classification algorithms and ensemble approaches.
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
