import streamlit as st
import pandas as pd
import joblib

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ----------------------------------
# LOAD MODEL
# ----------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("churn_model.pkl")
    features = joblib.load("feature_columns.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, features, scaler


model, feature_columns, scaler = load_model()


# ----------------------------------
# TITLE
# ----------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer "
    "is likely to leave the company."
)

st.divider()


# ----------------------------------
# CUSTOMER INFORMATION
# ----------------------------------

st.header("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )


with col2:

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )


with col3:

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


# ----------------------------------
# INTERNET SERVICES
# ----------------------------------

st.divider()

st.header("🌐 Internet Services")

col4, col5, col6 = st.columns(3)

service_options = [
    "No",
    "Yes",
    "No internet service"
]

with col4:

    online_security = st.selectbox(
        "Online Security",
        service_options
    )

    online_backup = st.selectbox(
        "Online Backup",
        service_options
    )


with col5:

    device_protection = st.selectbox(
        "Device Protection",
        service_options
    )

    tech_support = st.selectbox(
        "Tech Support",
        service_options
    )


with col6:

    streaming_tv = st.selectbox(
        "Streaming TV",
        service_options
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        service_options
    )


# ----------------------------------
# BILLING INFORMATION
# ----------------------------------

st.divider()

st.header("💰 Billing Information")

col7, col8 = st.columns(2)

with col7:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0,
        step=1.0
    )


with col8:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0,
        step=10.0
    )


# ----------------------------------
# PREDICTION FUNCTION
# ----------------------------------

def preprocess_input():

    data = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    df_input = pd.DataFrame([data])

    # Match the cleaned dataset encoding
    binary_columns = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling"
    ]

    # This assumes Female=0, Male=1
    df_input["gender"] = df_input["gender"].map({
        "Female": 0,
        "Male": 1
    })

    for col in binary_columns:

        if col != "gender":

            df_input[col] = df_input[col].map({
                "No": 0,
                "Yes": 1
            })

    # One-hot encode categorical columns
    df_input = pd.get_dummies(
        df_input,
        columns=[
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaymentMethod"
        ],
        drop_first=True,
        dtype=int
    )

    # Align with training columns
    df_input = df_input.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return df_input


# ----------------------------------
# PREDICT BUTTON
# ----------------------------------

st.divider()

if st.button(
    "🔍 Predict Customer Churn",
    use_container_width=True
):

    # Step 1: Preprocess input
    input_data = preprocess_input()

    # Step 2: Scale input
    input_scaled = scaler.transform(input_data)

    # Step 3: Predict
    prediction = model.predict(input_scaled)[0]

    # Step 4: Calculate probability
    churn_probability = None

    if hasattr(model, "predict_proba"):

        classes = list(model.classes_)

        if 1 in classes:
            churn_index = classes.index(1)

        elif "Yes" in classes:
            churn_index = classes.index("Yes")

        else:
            churn_index = None

        if churn_index is not None:

            churn_probability = model.predict_proba(
                input_scaled  # CORRECTED
            )[0][churn_index]

    # Step 5: Display result
    st.subheader("Prediction Result")

    if prediction in [1, "Yes"]:

        st.error(
            "⚠️ Customer is likely to CHURN"
        )

    else:

        st.success(
            "✅ Customer is likely to STAY"
        )

    # Step 6: Display probability
    if churn_probability is not None:

        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        st.progress(
            float(churn_probability)
        )