"""Streamlit web application for interactive Telco Customer Churn prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_preprocessing import DataPreprocessor  # noqa: E402, F401 (needed for joblib unpickling)

MODELS_DIR = ROOT_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main {
        padding: 1.5rem 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }
    .prediction-box {
        padding: 1.75rem;
        border-radius: 12px;
        margin: 0.75rem 0 1rem 0;
        text-align: center;
    }
    .churn-yes {
        background-color: #ffebee;
        border: 2px solid #f44336;
        color: #1a1a1a;
    }
    .churn-no {
        background-color: #e8f5e9;
        border: 2px solid #4caf50;
        color: #1a1a1a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    """Load the trained model, fitted preprocessor, and evaluation metrics."""
    model_files = sorted(MODELS_DIR.glob("best_model_*.pkl"))
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"

    if not model_files or not preprocessor_path.exists():
        return None, None, None

    model = joblib.load(model_files[0])
    preprocessor = joblib.load(preprocessor_path)

    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    return model, preprocessor, metrics


def get_default_profile(profile: str | None) -> dict:
    """Return preset customer profiles for quick testing."""
    if profile == "high_risk":
        return {
            "gender": "Female",
            "senior_citizen": "No",
            "partner": "No",
            "dependents": "No",
            "tenure": 3,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "Yes",
            "streaming_movies": "Yes",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check",
            "monthly_charges": 85.0,
            "total_charges": 255.0,
        }
    if profile == "low_risk":
        return {
            "gender": "Male",
            "senior_citizen": "No",
            "partner": "Yes",
            "dependents": "Yes",
            "tenure": 48,
            "phone_service": "Yes",
            "multiple_lines": "Yes",
            "internet_service": "Fiber optic",
            "online_security": "Yes",
            "online_backup": "Yes",
            "device_protection": "Yes",
            "tech_support": "Yes",
            "streaming_tv": "Yes",
            "streaming_movies": "Yes",
            "contract": "Two year",
            "paperless_billing": "No",
            "payment_method": "Credit card (automatic)",
            "monthly_charges": 105.0,
            "total_charges": 5040.0,
        }
    return {
        "gender": "Male",
        "senior_citizen": "No",
        "partner": "No",
        "dependents": "No",
        "tenure": 12,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "DSL",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 70.0,
        "total_charges": 840.0,
    }


def preprocess_input(input_df: pd.DataFrame, preprocessor: DataPreprocessor) -> pd.DataFrame:
    """Delegate inference preprocessing directly to the fitted DataPreprocessor."""
    return preprocessor.transform(input_df)


def identify_risk_factors(customer: dict) -> list[str]:
    """Identify interpretable churn risk indicators from customer attributes."""
    risk_factors: list[str] = []
    if customer["Contract"] == "Month-to-month":
        risk_factors.append("Month-to-month contract")
    if customer["tenure"] < 12:
        risk_factors.append("Short tenure (< 12 months)")
    if customer["MonthlyCharges"] > 80:
        risk_factors.append("High monthly charges (> $80)")
    if customer["OnlineSecurity"] == "No":
        risk_factors.append("No online security add-on")
    if customer["TechSupport"] == "No":
        risk_factors.append("No tech support add-on")
    if customer["PaymentMethod"] == "Electronic check":
        risk_factors.append("Electronic check payment method")
    if customer["Partner"] == "No":
        risk_factors.append("No partner on account")
    return risk_factors


def main() -> None:
    st.title("Customer Churn Prediction System")
    st.caption(
        "Predict telecom customer churn probability using a leak-free scikit-learn ML pipeline."
    )
    st.markdown("---")

    model, preprocessor, metrics_info = load_artifacts()
    if model is None or preprocessor is None:
        st.error(
            "No trained model artifacts found in `models/`. Run `python -m src.train` first."
        )
        st.stop()

    if "test_profile" not in st.session_state:
        st.session_state.test_profile = None

    with st.sidebar:
        st.header("Model Information")
        if metrics_info:
            m = metrics_info["metrics"]
            st.markdown(
                f"""
                **Best Model:** {metrics_info['best_model']}  
                **Test ROC-AUC:** {m['roc_auc']:.4f}  
                **5-Fold CV ROC-AUC:** {m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}  
                **Test Accuracy:** {m['accuracy'] * 100:.2f}%  
                **F1-Score:** {m['f1']:.4f}  
                **Recall:** {m['recall']:.4f}  
                **Precision:** {m['precision']:.4f}
                """
            )
        else:
            st.write(f"**Model:** `{type(model).__name__}`")

        st.markdown("---")
        st.markdown("### How to Use")
        st.markdown(
            """
            1. Enter customer details (or pick a preset below)
            2. Click **Predict Churn**
            3. Review probability score & risk factors
            """
        )

        st.markdown("---")
        st.markdown("### Quick Test Profiles")
        if st.button("Load High-Risk Profile"):
            st.session_state.test_profile = "high_risk"
        if st.button("Load Low-Risk Profile"):
            st.session_state.test_profile = "low_risk"
        if st.button("Reset Default Profile"):
            st.session_state.test_profile = None

    defaults = get_default_profile(st.session_state.test_profile)
    col1, col2 = st.columns([2, 1], gap="large")

    with col1:
        st.header("Customer Information")
        with st.form("customer_form"):
            st.subheader("Demographics")
            demo_col1, demo_col2, demo_col3 = st.columns(3)
            with demo_col1:
                gender = st.selectbox(
                    "Gender", ["Male", "Female"], index=0 if defaults["gender"] == "Male" else 1
                )
                senior_citizen = st.selectbox(
                    "Senior Citizen",
                    ["No", "Yes"],
                    index=0 if defaults["senior_citizen"] == "No" else 1,
                )
            with demo_col2:
                partner = st.selectbox(
                    "Has Partner",
                    ["No", "Yes"],
                    index=0 if defaults["partner"] == "No" else 1,
                )
                dependents = st.selectbox(
                    "Has Dependents",
                    ["No", "Yes"],
                    index=0 if defaults["dependents"] == "No" else 1,
                )
            with demo_col3:
                tenure = st.slider("Tenure (months)", 0, 72, defaults["tenure"])

            st.markdown("---")
            st.subheader("Account Information")
            acc_col1, acc_col2, acc_col3 = st.columns(3)
            contract_options = ["Month-to-month", "One year", "Two year"]
            payment_options = [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            with acc_col1:
                contract = st.selectbox(
                    "Contract Type",
                    contract_options,
                    index=contract_options.index(defaults["contract"]),
                )
                paperless_billing = st.selectbox(
                    "Paperless Billing",
                    ["No", "Yes"],
                    index=0 if defaults["paperless_billing"] == "No" else 1,
                )
            with acc_col2:
                payment_method = st.selectbox(
                    "Payment Method",
                    payment_options,
                    index=payment_options.index(defaults["payment_method"]),
                )
            with acc_col3:
                monthly_charges = st.number_input(
                    "Monthly Charges ($)",
                    min_value=0.0,
                    max_value=200.0,
                    value=float(defaults["monthly_charges"]),
                    step=5.0,
                )
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=10000.0,
                    value=float(defaults["total_charges"]),
                    step=50.0,
                )

            st.markdown("---")
            st.subheader("Services")
            phone_opts = ["No", "Yes", "No phone service"]
            internet_opts = ["DSL", "Fiber optic", "No"]
            addon_opts = ["No", "Yes", "No internet service"]

            serv_col1, serv_col2 = st.columns(2)
            with serv_col1:
                phone_service = st.selectbox(
                    "Phone Service",
                    ["No", "Yes"],
                    index=0 if defaults["phone_service"] == "No" else 1,
                )
                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    phone_opts,
                    index=phone_opts.index(defaults["multiple_lines"]),
                )
                internet_service = st.selectbox(
                    "Internet Service",
                    internet_opts,
                    index=internet_opts.index(defaults["internet_service"]),
                )
            with serv_col2:
                online_security = st.selectbox(
                    "Online Security",
                    addon_opts,
                    index=addon_opts.index(defaults["online_security"]),
                )
                online_backup = st.selectbox(
                    "Online Backup",
                    addon_opts,
                    index=addon_opts.index(defaults["online_backup"]),
                )
                device_protection = st.selectbox(
                    "Device Protection",
                    addon_opts,
                    index=addon_opts.index(defaults["device_protection"]),
                )

            serv_col3, serv_col4 = st.columns(2)
            with serv_col3:
                tech_support = st.selectbox(
                    "Tech Support",
                    addon_opts,
                    index=addon_opts.index(defaults["tech_support"]),
                )
            with serv_col4:
                streaming_tv = st.selectbox(
                    "Streaming TV",
                    addon_opts,
                    index=addon_opts.index(defaults["streaming_tv"]),
                )
                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    addon_opts,
                    index=addon_opts.index(defaults["streaming_movies"]),
                )

            submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

    with col2:
        st.header("Prediction Results")

        if submitted:
            customer_record = {
                "customerID": "PRED-001",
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
                "TotalCharges": total_charges,
            }
            input_df = pd.DataFrame([customer_record])

            try:
                processed_data = preprocess_input(input_df, preprocessor)
                prediction = int(model.predict(processed_data)[0])
                proba = model.predict_proba(processed_data)[0]
                churn_prob = float(proba[1]) * 100
                stay_prob = float(proba[0]) * 100

                if prediction == 1:
                    st.markdown(
                        f"""
                        <div class="prediction-box churn-yes">
                            <h3 style="color: #d32f2f; margin: 0;">HIGH CHURN RISK</h3>
                            <p style="margin: 0.35rem 0;">Customer is likely to churn</p>
                            <h1 style="color: #d32f2f; margin: 0;">{churn_prob:.1f}%</h1>
                            <p style="margin: 0.25rem 0 0 0;">Churn Probability</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.warning("Recommendation: Trigger proactive retention outreach.")
                    st.markdown(
                        """
                        **Suggested Actions**
                        - Offer a targeted discount or annual-contract incentive
                        - Provide proactive support check-in (security / tech support bundle)
                        - Review billing method and plan fit
                        """
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="prediction-box churn-no">
                            <h3 style="color: #2e7d32; margin: 0;">LOW CHURN RISK</h3>
                            <p style="margin: 0.35rem 0;">Customer is likely to stay</p>
                            <h1 style="color: #2e7d32; margin: 0;">{stay_prob:.1f}%</h1>
                            <p style="margin: 0.25rem 0 0 0;">Retention Probability</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.success("Retention outlook is healthy.")
                    st.markdown(
                        """
                        **Suggested Actions**
                        - Maintain service reliability and billing transparency
                        - Enroll or reward via loyalty benefits
                        - Schedule periodic satisfaction check-ins
                        """
                    )

                st.markdown("### Confidence Breakdown")
                fig = go.Figure(
                    go.Bar(
                        x=[stay_prob, churn_prob],
                        y=["Will Stay", "Will Churn"],
                        orientation="h",
                        marker=dict(color=["#4caf50", "#f44336"]),
                        text=[f"{stay_prob:.1f}%", f"{churn_prob:.1f}%"],
                        textposition="auto",
                    )
                )
                fig.update_layout(
                    height=190,
                    margin=dict(l=0, r=0, t=8, b=0),
                    xaxis=dict(range=[0, 100], showticklabels=False),
                    yaxis=dict(showticklabels=True),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("### Key Risk Factors")
                factors = identify_risk_factors(customer_record)
                if factors:
                    for factor in factors:
                        st.markdown(f"- {factor}")
                else:
                    st.markdown("- No major risk factors flagged.")

                with st.expander("View processed feature vector"):
                    st.dataframe(processed_data)

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.info("Fill in customer details on the left and click **Predict Churn**.")
            st.markdown(
                """
                ### Quick Start
                Use the sidebar presets to test edge cases immediately:
                - **High-Risk Profile:** new customer, month-to-month, fiber optic, no add-ons
                - **Low-Risk Profile:** 48-month tenure, 2-year contract, full add-on suite
                """
            )


if __name__ == "__main__":
    main()
