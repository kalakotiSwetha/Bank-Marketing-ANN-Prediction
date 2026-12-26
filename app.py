
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf

# --------------------------------
# 1. LOAD TRAINED MODEL
# --------------------------------

model = tf.keras.models.load_model("ann_model.keras")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

number_columns = [
    "age", "balance", "day",
    "campaign", "pdays", "previous"
]

def get_options(column):
    prefix = column + "_"
    return [
        name[len(prefix):]
        for name in columns
        if name.startswith(prefix)
    ]

# --------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="BankVision | AI Prediction",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------
# 3. CUSTOM DESIGN
# --------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef3ff, #f8faff);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #092957, #171b50);
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(110deg, #102b58, #1769c2, #6538bd);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 5px;
}

.hero p {
    color: #e4edff;
    font-size: 16px;
}

.section-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #dce6f7;
    box-shadow: 0 4px 15px rgba(25, 55, 100, 0.07);
    margin-bottom: 12px;
}

.section-heading {
    color: #15376d;
    font-size: 22px;
    font-weight: 750;
    margin-bottom: 15px;
}

div.stButton > button {
    background: linear-gradient(90deg, #7939e8, #086edc);
    color: white;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: bold;
}

div.stButton > button:hover {
    color: white;
    border: 1px solid #ffffff;
}

.result-card {
    background: linear-gradient(110deg, #e1ffed, #f4fff8);
    border: 1px solid #9ce4b8;
    padding: 24px;
    border-radius: 18px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #536987;
    padding: 22px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# 4. SIDEBAR
# --------------------------------

with st.sidebar:
    st.markdown("<h1>🏦 BankVision</h1>", unsafe_allow_html=True)
    st.caption("Smarter Insights. Better Banking.")
    st.divider()

    st.markdown("### 🏠 Prediction")
    st.markdown("### 📊 About Project")
    st.markdown("### 🧠 Model Information")
    st.markdown("### 📈 Model Insights")

    st.divider()

    st.markdown("### 🧠 Our Model")
    st.write("Artificial Neural Network")
    st.success("Model Test Accuracy: 79.43%")
    st.caption("Bank Marketing Campaign Project")

# --------------------------------
# 5. HERO SECTION
# --------------------------------

st.markdown("""
<div class="hero">
    <h1>Bank Marketing Campaign Prediction</h1>
    <p>Predict customer interest in term deposits using Artificial Neural Networks.</p>
    <p>✨ Smarter decisions | AI-powered insights | Data-driven banking</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------
# 6. CUSTOMER DETAILS
# --------------------------------

st.markdown(
    '<div class="section-heading">👤 Customer Details</div>',
    unsafe_allow_html=True
)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", 18, 100, 35)
        balance = st.number_input("Account Balance", value=5000)

    with c2:
        day = st.number_input("Last Contact Day", 1, 31, 15)
        campaign = st.number_input("Number of Contacts", 1, value=1)

    with c3:
        pdays = st.number_input("Days Since Previous Contact", -1, value=-1)
        previous = st.number_input("Previous Contacts", 0, value=0)

# --------------------------------
# 7. CUSTOMER CATEGORIES
# --------------------------------

st.markdown(
    '<div class="section-heading">📋 Customer Categories</div>',
    unsafe_allow_html=True
)

with st.container(border=True):
    c1, c2, c3 = st.columns(3)

    with c1:
        job = st.selectbox("Job", get_options("job"))
        marital = st.selectbox("Marital Status", get_options("marital"))
        education = st.selectbox("Education", get_options("education"))

    with c2:
        default = st.selectbox("Credit Default", get_options("default"))
        housing = st.selectbox("Housing Loan", get_options("housing"))
        loan = st.selectbox("Personal Loan", get_options("loan"))

    with c3:
        contact = st.selectbox("Contact Type", get_options("contact"))
        month = st.selectbox("Last Contact Month", get_options("month"))
        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            get_options("poutcome")
        )

# --------------------------------
# 8. PREDICTION
# --------------------------------

st.write("")

_, button_col, _ = st.columns([1, 2, 1])

with button_col:
    predict = st.button(
        "✨ Predict Subscription",
        use_container_width=True
    )

if predict:

    input_data = pd.DataFrame([{
        "age": age,
        "balance": balance,
        "day": day,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "poutcome": poutcome
    }])

    input_data = pd.get_dummies(input_data, dtype=float)

    input_data = input_data.reindex(
        columns=columns,
        fill_value=0
    )

    input_data[number_columns] = scaler.transform(
        input_data[number_columns]
    )

    probability = float(
        model.predict(
            input_data.astype(float),
            verbose=0
        )[0][0]
    )

    st.markdown(
        '<div class="section-heading">🎯 Prediction Result</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        result_col, probability_col = st.columns(2)

        with result_col:
            if probability > 0.5:
                st.success("✅ Customer is likely to subscribe: YES")
            else:
                st.warning("❌ Customer is unlikely to subscribe: NO")

        with probability_col:
            st.metric(
                "Subscription Probability",
                f"{probability:.2%}"
            )

        st.progress(probability)

        st.caption(
            "Probability is the ANN model's estimated subscription score."
        )

# --------------------------------
# 9. FOOTER
# --------------------------------

st.markdown("""
<div class="footer">
    🛡️ Trusted Analytics &nbsp; | &nbsp;
    ⚡ AI Powered &nbsp; | &nbsp;
    📊 Data Driven Decisions
    <br><br>
    BankVision | Artificial Neural Network | Bank Marketing Project
</div>
""", unsafe_allow_html=True)
