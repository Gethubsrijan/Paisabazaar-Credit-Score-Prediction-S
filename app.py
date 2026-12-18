from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
PB_LOGO_PATH = ASSETS_DIR / "pb_logo.png"

MODEL_FILENAME = "paisabazaar_credit_score_model.pkl"

st.set_page_config(
    page_title="Paisabazaar | Credit Score Prediction Dashboard",
    page_icon=str(PB_LOGO_PATH) if PB_LOGO_PATH.exists() else "💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# EXACT 22 MODEL FEATURES
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "Month",
    "Age",
    "Occupation",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Credit_Mix",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Credit_History_Age",
    "Payment_of_Min_Amount",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Payment_Behaviour",
    "Monthly_Balance",
]


# ---------------------------------------------------------------------------
# FINTECH DASHBOARD CSS
# ---------------------------------------------------------------------------

DASHBOARD_CSS = """
<style>
    :root {
        --bg-canvas: #EEF3F8;
        --bg-card: #FFFFFF;
        --navy-dark: #0F2942;
        --teal-accent: #0B7A85;
        --text-main: #0F172A;
        --text-muted: #475569;
        --border-light: #DCE5EF;
    }

    .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-main);
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--border-light);
    }

    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: var(--text-main) !important;
    }

    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div {
        color: #0F172A !important;
        font-weight: 600 !important;
    }

    h1, h2, h3, h4 {
        color: var(--navy-dark) !important;
        font-weight: 700 !important;
    }

    p, label, span, li {
        color: var(--text-main);
    }

    .top-banner {
        background: linear-gradient(
            115deg, #0F2942 0%, #143B5E 55%, #0B7A85 100%
        );
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(15, 41, 66, 0.12);
    }

    .top-banner h1,
    .top-banner p,
    .top-banner span {
        color: #FFFFFF !important;
    }

    .dash-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-light);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 3px 12px rgba(15, 41, 66, 0.05);
    }

    .card-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-muted) !important;
        margin-bottom: 6px;
    }

    .card-metric {
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--navy-dark) !important;
        line-height: 1.2;
    }

    .card-sub {
        font-size: 0.85rem;
        color: var(--text-muted) !important;
        margin-top: 4px;
    }

    div[data-testid="stForm"] {
        background-color: var(--bg-card);
        padding: 22px 24px;
        border-radius: 16px;
        border: 1px solid var(--border-light);
        box-shadow: 0 4px 16px rgba(15, 41, 66, 0.06);
    }

    div.stFormSubmitButton > button {
        background: linear-gradient(
            90deg, #0F2942 0%, #0B7A85 100%
        );
        color: #FFFFFF !important;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.25rem;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
    }

    div.stFormSubmitButton > button:hover {
        background: linear-gradient(
            90deg, #091B2C 0%, #085E67 100%
        );
        color: #FFFFFF !important;
    }

    .app-footer {
        text-align: center;
        padding: 16px 12px;
        margin-top: 28px;
        border-top: 1px solid var(--border-light);
    }

    .app-footer p {
        color: var(--text-muted) !important;
        font-size: 0.85rem;
        margin: 2px 0;
    }

    @media (max-width: 768px) {
        .top-banner {
            padding: 18px;
        }

        .card-metric {
            font-size: 1.35rem;
        }
    }
</style>
"""

st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():

    model_path = BASE_DIR / MODEL_FILENAME

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    loaded_model = joblib.load(model_path)

    if not hasattr(loaded_model, "predict"):
        raise TypeError("The loaded model does not support prediction.")

    if not hasattr(loaded_model, "predict_proba"):
        raise TypeError(
            "The loaded model does not support probability prediction."
        )

    if hasattr(loaded_model, "feature_names_in_"):

        expected_features = list(loaded_model.feature_names_in_)

        if expected_features != FEATURE_COLUMNS:
            raise ValueError(
                "Model feature order does not match the dashboard.\n"
                f"Model expects: {expected_features}\n"
                f"Dashboard sends: {FEATURE_COLUMNS}"
            )

    return loaded_model


model = None
model_load_error = ""

try:
    model = load_model()
except Exception as exc:
    model_load_error = str(exc)


# ---------------------------------------------------------------------------
# CATEGORICAL OPTIONS
# ---------------------------------------------------------------------------

OCCUPATIONS = [
    "Accountant",
    "Architect",
    "Developer",
    "Doctor",
    "Engineer",
    "Entrepreneur",
    "Journalist",
    "Lawyer",
    "Manager",
    "Mechanic",
    "Media_Manager",
    "Musician",
    "Scientist",
    "Teacher",
    "Writer",
]

CREDIT_MIX_OPTIONS = ["Bad", "Good", "Standard"]

MIN_PAYMENT_OPTIONS = ["No", "NM", "Yes"]

PAYMENT_BEHAVIOUR_OPTIONS = [
    "High_spent_Small_value_payments",
    "Low_spent_Large_value_payments",
    "Low_spent_Medium_value_payments",
    "Low_spent_Small_value_payments",
    "High_spent_Medium_value_payments",
    "High_spent_Large_value_payments",
]


# ---------------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------------

def validate_profile_inputs(
    values: Dict[str, Any]
) -> Tuple[bool, List[str]]:

    errors = []

    if not 1 <= values["Month"] <= 8:
        errors.append("Month must be between 1 and 8.")

    if not 18 <= values["Age"] <= 100:
        errors.append("Age must be between 18 and 100.")

    numeric_nonnegative = [
        "Annual_Income",
        "Monthly_Inhand_Salary",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
        "Interest_Rate",
        "Num_of_Loan",
        "Delay_from_due_date",
        "Num_of_Delayed_Payment",
        "Changed_Credit_Limit",
        "Num_Credit_Inquiries",
        "Outstanding_Debt",
        "Credit_Utilization_Ratio",
        "Credit_History_Age",
        "Total_EMI_per_month",
        "Amount_invested_monthly",
        "Monthly_Balance",
    ]

    for feature in numeric_nonnegative:
        if values[feature] < 0:
            errors.append(
                f"{feature.replace('_', ' ')} cannot be negative."
            )

    if values["Credit_Utilization_Ratio"] > 100:
        errors.append(
            "Credit Utilization Ratio must not exceed 100%."
        )

    if values["Occupation"] not in OCCUPATIONS:
        errors.append("Please select a valid occupation.")

    if values["Credit_Mix"] not in CREDIT_MIX_OPTIONS:
        errors.append("Please select a valid Credit Mix.")

    if values["Payment_of_Min_Amount"] not in MIN_PAYMENT_OPTIONS:
        errors.append("Please select a valid minimum payment option.")

    if values["Payment_Behaviour"] not in PAYMENT_BEHAVIOUR_OPTIONS:
        errors.append("Please select a valid Payment Behaviour.")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# RESULT STYLING
# ---------------------------------------------------------------------------

def get_category_style(pred_label: str) -> Dict[str, Any]:

    clean = str(pred_label).strip().capitalize()

    if clean == "Good":
        return {
            "label": "Good",
            "accent": "#059669",
            "needle_deg": 60.0,
            "desc": "Predicted credit category: Good.",
            "background": "#D1FAE5",
            "border": "#059669",
            "text": "#064E3B",
        }

    if clean == "Poor":
        return {
            "label": "Poor",
            "accent": "#DC2626",
            "needle_deg": -60.0,
            "desc": "Predicted credit category: Poor.",
            "background": "#FEE2E2",
            "border": "#DC2626",
            "text": "#7F1D1D",
        }

    return {
        "label": "Standard",
        "accent": "#D97706",
        "needle_deg": 0.0,
        "desc": "Predicted credit category: Standard.",
        "background": "#FEF3C7",
        "border": "#D97706",
        "text": "#78350F",
    }


# ---------------------------------------------------------------------------
# HTML RESULT COMPONENTS
# ---------------------------------------------------------------------------

def render_outcome_banner(style_info: Dict[str, Any]):

    html = f"""
    <html>
    <body style="margin:0;padding:0;font-family:Arial,sans-serif;">
        <div style="
            background:{style_info['background']};
            border:2px solid {style_info['border']};
            border-radius:14px;
            padding:20px 24px;
            box-sizing:border-box;
        ">
            <div style="
                font-size:24px;
                font-weight:800;
                margin-bottom:6px;
                color:{style_info['text']};
            ">
                Predicted Category: {style_info['label'].upper()}
            </div>
            <div style="
                font-size:15px;
                font-weight:500;
                line-height:1.45;
                color:{style_info['text']};
            ">
                {style_info['desc']}
            </div>
        </div>
    </body>
    </html>
    """

    st.components.v1.html(
        html,
        height=115,
        scrolling=False
    )


def render_metric_card(
    label: str,
    metric: str,
    description: str
):

    html = f"""
    <html>
    <body style="margin:0;padding:0;font-family:Arial,sans-serif;">
        <div style="
            background:#FFFFFF;
            border:1px solid #DCE5EF;
            border-radius:14px;
            padding:18px 15px;
            box-sizing:border-box;
            min-height:120px;
            box-shadow:0 3px 12px rgba(15,41,66,0.05);
        ">
            <div style="
                font-size:12px;
                font-weight:700;
                text-transform:uppercase;
                letter-spacing:0.05em;
                color:#475569;
                margin-bottom:8px;
            ">
                {label}
            </div>
            <div style="
                font-size:25px;
                font-weight:800;
                color:#0F2942;
                line-height:1.2;
            ">
                {metric}
            </div>
            <div style="
                font-size:13px;
                color:#475569;
                margin-top:7px;
            ">
                {description}
            </div>
        </div>
    </body>
    </html>
    """

    st.components.v1.html(
        html,
        height=145,
        scrolling=False
    )


# ---------------------------------------------------------------------------
# ANIMATED SPEEDOMETER
# ---------------------------------------------------------------------------

def render_animated_speedometer(
    needle_deg: float,
    accent_color: str,
    category_label: str
):

    overshoot = needle_deg + (
        6.0 if needle_deg <= 0 else -6.0
    )

    html = f"""
    <html>
    <head>
    <style>
        html, body {{
            margin:0;
            padding:0;
            background:#FFFFFF;
            font-family:Arial,sans-serif;
        }}

        .card-box {{
            background:#FFFFFF;
            border:1px solid #DCE5EF;
            border-radius:14px;
            padding:16px;
            text-align:center;
        }}

        .card-title {{
            font-size:16px;
            font-weight:700;
            color:#0F2942;
            margin-bottom:6px;
        }}

        @keyframes sweepNeedle {{
            0% {{ transform:rotate(-80deg); }}
            72% {{ transform:rotate({overshoot}deg); }}
            100% {{ transform:rotate({needle_deg}deg); }}
        }}

        .speedo-needle {{
            transform-origin:160px 146px;
            animation:sweepNeedle 1.15s
                cubic-bezier(0.22,1,0.36,1) forwards;
        }}

        .status-pill {{
            display:inline-block;
            margin-top:6px;
            padding:4px 14px;
            border-radius:999px;
            font-size:15px;
            font-weight:800;
            color:#FFFFFF;
            background:{accent_color};
        }}
    </style>
    </head>

    <body>
        <div class="card-box">
            <div class="card-title">
                Credit Category Speedometer
            </div>

            <svg viewBox="0 0 320 165"
                 style="width:100%;max-width:340px;height:auto;">

                <path d="M 44 146 A 116 116 0 0 1 102 45.55"
                      fill="none" stroke="#EF4444" stroke-width="20"/>

                <path d="M 102 45.55 A 116 116 0 0 1 218 45.55"
                      fill="none" stroke="#F59E0B" stroke-width="20"/>

                <path d="M 218 45.55 A 116 116 0 0 1 276 146"
                      fill="none" stroke="#10B981" stroke-width="20"/>

                <text x="50" y="96" fill="#991B1B"
                      font-size="12" font-weight="700">Poor</text>

                <text x="160" y="18" fill="#92400E"
                      font-size="12" font-weight="700"
                      text-anchor="middle">Standard</text>

                <text x="270" y="96" fill="#065F46"
                      font-size="12" font-weight="700"
                      text-anchor="middle">Good</text>

                <g class="speedo-needle">
                    <polygon points="155,146 160,46 165,146"
                             fill="#0F2942"/>

                    <circle cx="160" cy="146" r="10"
                            fill="{accent_color}"
                            stroke="#0F2942"
                            stroke-width="2.5"/>
                </g>
            </svg>

            <div class="status-pill">
                {category_label.upper()}
            </div>
        </div>
    </body>
    </html>
    """

    st.components.v1.html(
        html,
        height=285,
        scrolling=False
    )


# ---------------------------------------------------------------------------
# PROFILE BAR CHART
# ---------------------------------------------------------------------------

def render_profile_bars(values: Dict[str, Any]):

    items = [
        (
            "Credit Utilization (%)",
            float(values["Credit_Utilization_Ratio"]),
            "#0B7A85"
        ),
        (
            "Delayed Payments",
            float(values["Num_of_Delayed_Payment"]),
            "#DC2626"
        ),
        (
            "Credit Cards",
            float(values["Num_Credit_Card"]),
            "#0F2942"
        ),
        (
            "Active Loans",
            float(values["Num_of_Loan"]),
            "#2563EB"
        ),
        (
            "Bank Accounts",
            float(values["Num_Bank_Accounts"]),
            "#475569"
        ),
    ]

    max_val = max([v for _, v, _ in items] + [10.0])

    rows_html = ""

    for label, val, color in items:

        pct = max(3.0, min(100.0, (val / max_val) * 100.0))

        rows_html += f"""
        <div style="margin-bottom:11px;">
            <div style="
                display:flex;
                justify-content:space-between;
                font-size:13px;
                font-weight:600;
                color:#0F172A;
                margin-bottom:4px;
            ">
                <span>{label}</span>
                <span>{val:g}</span>
            </div>

            <div style="
                width:100%;
                height:11px;
                background:#E2E8F0;
                border-radius:999px;
                overflow:hidden;
            ">
                <div style="
                    width:{pct:.1f}%;
                    height:100%;
                    background:{color};
                "></div>
            </div>
        </div>
        """

    html = f"""
    <html>
    <body style="
        margin:0;
        background:#FFFFFF;
        font-family:Arial,sans-serif;
    ">
        <div style="
            background:#FFFFFF;
            border:1px solid #DCE5EF;
            border-radius:14px;
            padding:16px 20px;
            height:251px;
            box-sizing:border-box;
        ">
            <div style="
                font-size:16px;
                font-weight:700;
                color:#0F2942;
                margin-bottom:12px;
                text-align:center;
            ">
                Credit &amp; Account Profile Overview
            </div>

            {rows_html}
        </div>
    </body>
    </html>
    """

    st.components.v1.html(
        html,
        height=285,
        scrolling=False
    )


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------

with st.sidebar:

    logo_left, logo_center, logo_right = st.columns([1, 3, 1])

    with logo_center:

        text_logo_path = ASSETS_DIR / "paisabazaar_text.jpeg"

        if PB_LOGO_PATH.exists():
            st.image(str(PB_LOGO_PATH), width=90)

        if text_logo_path.exists():
            st.image(str(text_logo_path), width=230)

    st.caption("Credit Score Prediction Dashboard")

    nav_section = st.radio(
        "Navigation",
        options=[
            "Overview & Predictor",
            "22 Input Features",
            "Model Info",
        ],
        index=0,
    )

    st.divider()

    st.markdown("**Model File Status**")

    if model is not None:
        st.success(f"Ready: {MODEL_FILENAME}")
    else:
        st.error(f"Not loaded: {MODEL_FILENAME}")

    st.divider()

    st.caption("Credit Score Prediction Dashboard")


# ---------------------------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------------------------

if PB_LOGO_PATH.exists():
    st.image(str(PB_LOGO_PATH), width=65)

st.markdown(
    '<div class="top-banner">'
    '<span style="font-size:0.82rem;letter-spacing:0.06em;'
    'text-transform:uppercase;opacity:0.9;">'
    "Overview Panel • Credit Score Assistant"
    "</span>"
    '<h1 style="margin:6px 0 4px 0;font-size:2rem;">'
    "Paisabazaar Credit Score Predictor"
    "</h1>"
    '<p style="margin:0;font-size:0.98rem;opacity:0.94;">'
    "Explore how financial profile factors map to Good, Standard, "
    "or Poor credit categories."
    "</p>"
    "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# VIEW 1: OVERVIEW & PREDICTOR
# ---------------------------------------------------------------------------

if nav_section == "Overview & Predictor":

    if model_load_error:
        st.error(
            f"Unable to load `{MODEL_FILENAME}`: "
            f"{model_load_error}. "
            "Check that the correct model file is in the project "
            "folder and that the required scikit-learn version "
            "is installed."
        )

    st.markdown("### 📋 Your Financial Snapshot")

    st.caption(
        "Enter your financial details across all 22 inputs "
        "and click Predict My Credit Score."
    )

    with st.form("credit_profile_form"):

        st.markdown("#### 👤 Personal & Income Details")

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            month = st.selectbox(
                "Month",
                options=list(range(1, 9)),
                index=0,
                help="Month value used in the training dataset.",
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30,
                step=1,
            )

            occupation = st.selectbox(
                "Occupation",
                OCCUPATIONS,
                index=4,
            )

            annual_income = st.number_input(
                "Annual Income",
                min_value=0.0,
                value=50000.0,
                step=1000.0,
            )

            monthly_salary = st.number_input(
                "Monthly Inhand Salary",
                min_value=0.0,
                value=4000.0,
                step=100.0,
            )

            bank_accounts = st.number_input(
                "Number of Bank Accounts",
                min_value=0,
                value=2,
                step=1,
            )

        with col2:

            credit_cards = st.number_input(
                "Number of Credit Cards",
                min_value=0,
                value=2,
                step=1,
            )

            interest_rate = st.number_input(
                "Interest Rate",
                min_value=0.0,
                value=10.0,
                step=0.5,
            )

            loans = st.number_input(
                "Number of Loans",
                min_value=0,
                value=1,
                step=1,
            )

            delay_due_date = st.number_input(
                "Delay From Due Date",
                min_value=0.0,
                value=5.0,
                step=1.0,
            )

            delayed_payments = st.number_input(
                "Number of Delayed Payments",
                min_value=0,
                value=2,
                step=1,
            )

            changed_credit_limit = st.number_input(
                "Changed Credit Limit",
                min_value=0.0,
                value=10.0,
                step=1.0,
            )

        with col3:

            credit_inquiries = st.number_input(
                "Number of Credit Inquiries",
                min_value=0,
                value=4,
                step=1,
            )

            outstanding_debt = st.number_input(
                "Outstanding Debt",
                min_value=0.0,
                value=1000.0,
                step=50.0,
            )

            utilization = st.number_input(
                "Credit Utilization Ratio (%)",
                min_value=0.0,
                max_value=100.0,
                value=30.0,
                step=1.0,
            )

            history_age = st.number_input(
                "Credit History Age (Months)",
                min_value=0.0,
                value=120.0,
                step=1.0,
            )

            total_emi = st.number_input(
                "Total EMI Per Month",
                min_value=0.0,
                value=100.0,
                step=50.0,
            )

            amount_invested = st.number_input(
                "Amount Invested Monthly",
                min_value=0.0,
                value=100.0,
                step=50.0,
            )

        st.divider()

        st.markdown("#### 💳 Credit & Payment Behaviour")

        pay_col1, pay_col2, pay_col3 = st.columns(3, gap="large")

        with pay_col1:

            monthly_balance = st.number_input(
                "Monthly Balance",
                min_value=0.0,
                value=500.0,
                step=50.0,
            )

            credit_mix = st.selectbox(
                "Credit Mix",
                CREDIT_MIX_OPTIONS,
                index=2,
            )

        with pay_col2:

            min_payment = st.selectbox(
                "Payment of Minimum Amount",
                MIN_PAYMENT_OPTIONS,
                index=0,
            )

        with pay_col3:

            payment_behaviour = st.selectbox(
                "Payment Behaviour",
                PAYMENT_BEHAVIOUR_OPTIONS,
                index=0,
            )

        st.divider()

        submitted = st.form_submit_button(
            "Predict My Credit Score",
            use_container_width=True,
        )

    # -----------------------------------------------------------------------
    # CREATE INPUT AND PREDICT
    # -----------------------------------------------------------------------

    if submitted:

        profile_values = {
            "Month": int(month),
            "Age": int(age),
            "Annual_Income": float(annual_income),
            "Monthly_Inhand_Salary": float(monthly_salary),
            "Num_Bank_Accounts": int(bank_accounts),
            "Num_Credit_Card": int(credit_cards),
            "Interest_Rate": float(interest_rate),
            "Num_of_Loan": int(loans),
            "Delay_from_due_date": float(delay_due_date),
            "Num_of_Delayed_Payment": int(delayed_payments),
            "Changed_Credit_Limit": float(changed_credit_limit),
            "Num_Credit_Inquiries": int(credit_inquiries),
            "Outstanding_Debt": float(outstanding_debt),
            "Credit_Utilization_Ratio": float(utilization),
            "Credit_History_Age": float(history_age),
            "Total_EMI_per_month": float(total_emi),
            "Amount_invested_monthly": float(amount_invested),
            "Monthly_Balance": float(monthly_balance),
            "Occupation": str(occupation),
            "Credit_Mix": str(credit_mix),
            "Payment_of_Min_Amount": str(min_payment),
            "Payment_Behaviour": str(payment_behaviour),
        }

        is_valid, validation_errors = validate_profile_inputs(
            profile_values
        )

        if not is_valid:

            st.error("Please fix the following input issues:")

            for err in validation_errors:
                st.markdown(f"- {err}")

        elif model is None:

            st.error(
                "Prediction could not run because the trained model "
                "was not loaded. Check Model Info."
            )

        else:

            try:

                input_data = pd.DataFrame(
                    [
                        [profile_values[col] for col in FEATURE_COLUMNS]
                    ],
                    columns=FEATURE_COLUMNS,
                )

                prediction = model.predict(input_data)[0]
                probabilities = model.predict_proba(input_data)[0]

                model_classes = list(model.classes_)

                if len(model_classes) != len(probabilities):
                    raise ValueError(
                        "The number of model classes does not match "
                        "the number of prediction probabilities."
                    )

                class_probabilities = dict(
                    zip(model_classes, probabilities)
                )

                style_info = get_category_style(prediction)

                st.divider()

                st.markdown(
                    "### Your Predicted Credit Score Category"
                )

                st.markdown("### Prediction Probability")

                for category, probability in class_probabilities.items():

                    st.write(f"**{category}: {probability:.2%}**")
                    st.progress(float(probability))

                # Render the outcome banner as HTML.
                render_outcome_banner(style_info)

                # Render the four result cards.
                m1, m2, m3, m4 = st.columns(4)

                with m1:
                    render_metric_card(
                        "Predicted Category",
                        style_info["label"],
                        f"Model output: {prediction}",
                    )

                with m2:
                    render_metric_card(
                        "Credit Utilization",
                        f"{utilization:.1f}%",
                        "Credit limit usage",
                    )

                with m3:
                    render_metric_card(
                        "Outstanding Debt",
                        f"{outstanding_debt:,.0f}",
                        f"Active loans: {loans}",
                    )

                with m4:
                    render_metric_card(
                        "Delayed Payments",
                        str(delayed_payments),
                        f"History: {history_age:g} months",
                    )

                c_left, c_right = st.columns(2, gap="medium")

                with c_left:
                    render_animated_speedometer(
                        style_info["needle_deg"],
                        style_info["accent"],
                        style_info["label"],
                    )

                with c_right:
                    render_profile_bars(profile_values)

                with st.expander("View all 22 submitted input values"):

                    st.dataframe(
                        input_data.T.rename(
                            columns={0: "Submitted Value"}
                        ),
                        use_container_width=True,
                    )

            except Exception as pred_exc:

                st.error(
                    "Could not complete the prediction. "
                    f"Details: {pred_exc}"
                )


# ---------------------------------------------------------------------------
# VIEW 2: 22 INPUT FEATURES REFERENCE
# ---------------------------------------------------------------------------

elif nav_section == "22 Input Features":

    st.markdown("### 📊 Model Input Schema (22 Features)")

    st.caption(
        "These are the exact 22 columns passed to the original "
        "Paisabazaar trained model."
    )

    descriptions = {
        "Month": "Month number from the dataset",
        "Age": "Customer age in years",
        "Annual_Income": "Total annual income",
        "Monthly_Inhand_Salary": "Monthly in-hand salary",
        "Num_Bank_Accounts": "Number of bank accounts",
        "Num_Credit_Card": "Number of credit cards",
        "Interest_Rate": "Interest rate",
        "Num_of_Loan": "Number of loans",
        "Delay_from_due_date": "Delay from payment due date",
        "Num_of_Delayed_Payment": "Number of delayed payments",
        "Changed_Credit_Limit": "Changed credit limit",
        "Num_Credit_Inquiries": "Number of credit inquiries",
        "Outstanding_Debt": "Total outstanding debt",
        "Credit_Utilization_Ratio": "Credit utilization percentage",
        "Credit_History_Age": "Credit history age in months",
        "Total_EMI_per_month": "Total monthly EMI",
        "Amount_invested_monthly": "Monthly investment amount",
        "Monthly_Balance": "Monthly balance",
        "Occupation": "Customer occupation",
        "Credit_Mix": "Credit mix category",
        "Payment_of_Min_Amount": "Minimum payment status",
        "Payment_Behaviour": "Payment behaviour category",
    }

    schema_rows = []

    for index, feature in enumerate(FEATURE_COLUMNS, start=1):

        schema_rows.append({
            "#": index,
            "Feature Column": feature,
            "Description": descriptions[feature],
        })

    st.dataframe(
        pd.DataFrame(schema_rows),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# VIEW 3: MODEL INFORMATION
# ---------------------------------------------------------------------------

else:

    st.markdown("### 🧠 Model & Project Information")

    model_info_html = f"""
    <html>
    <body style="margin:0;font-family:Arial,sans-serif;">
        <div style="
            background:#FFFFFF;
            border:1px solid #DCE5EF;
            border-radius:14px;
            padding:18px 20px;
            color:#0F172A;
        ">
            <p><strong>Model Artifact:</strong>
                <code>{MODEL_FILENAME}</code>
            </p>

            <p><strong>Algorithm:</strong>
                Gradient Boosting Classifier
            </p>

            <p><strong>Input Features:</strong> 22</p>

            <p><strong>Target Categories:</strong>
                Good, Standard, Poor
            </p>

            <p><strong>Model State:</strong>
                Existing trained model loaded in read-only mode.
            </p>
        </div>
    </body>
    </html>
    """

    st.components.v1.html(
        model_info_html,
        height=210,
        scrolling=False
    )

    if model is not None:

        st.success(
            "The trained model has been loaded successfully."
        )

        if hasattr(model, "feature_names_in_"):

            st.write("Model feature verification:")

            st.success(
                "The model's 22 feature names and their order "
                "match the dashboard."
            )

    else:

        st.error(
            f"Model loading error: {model_load_error}"
        )


# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="app-footer">
        <p>
            <strong style="color:#0F2942;">Paisabazaar</strong>
            • Smart Credit Score Prediction | AI/ML Project
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if PB_LOGO_PATH.exists():

    footer_left, footer_center, footer_right = st.columns([1, 1, 1])

    with footer_center:
        st.image(str(PB_LOGO_PATH), width=45)