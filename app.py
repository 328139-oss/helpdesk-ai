
import streamlit as st
import pandas as pd

from pathlib import Path
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F4F7FB;
    color: #1E293B;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Main title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #17365D;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 17px;
    color: #64748B;
    margin-bottom: 25px;
}

/* Section headings */
.section-title {
    color: #17365D;
    font-size: 25px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* Metric cards */
.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    text-align: center;
    min-height: 125px;
}

.metric-label {
    font-size: 14px;
    color: #64748B;
    font-weight: 600;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    color: #17365D;
    margin-top: 8px;
}

/* Category cards */
.category-card {
    background: white;
    padding: 20px;
    border-radius: 13px;
    border: 1px solid #E2E8F0;
    text-align: center;
    min-height: 110px;
}

.category-name {
    font-size: 16px;
    font-weight: 700;
    color: #334155;
}

.category-count {
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

/* Input box */
.stTextArea textarea {
    background-color: white !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    color: #1E293B !important;
    padding: 14px !important;
}

/* Primary button */
.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-size: 16px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

/* Result card */
.result-card {
    background: white;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #BFDBFE;
    border-left: 6px solid #2563EB;
    margin-top: 20px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.result-label {
    font-size: 14px;
    color: #64748B;
    font-weight: 600;
}

.result-value {
    font-size: 27px;
    font-weight: 800;
    color: #17365D;
    margin-top: 8px;
}

/* Information panels */
.info-panel {
    background: white;
    padding: 22px;
    border-radius: 13px;
    border: 1px solid #E2E8F0;
    margin-bottom: 12px;
    line-height: 1.7;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding-top: 20px;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# DATASET SETTINGS
# ==================================================

DATA_FILE = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


# ==================================================
# LOAD AND VALIDATE DATA
# ==================================================

@st.cache_data
def load_data(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    required_columns = {"request", "category"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "The CSV must contain request and category columns."
        )

    df = df[["request", "category"]].copy()

    if df.isnull().any().any():
        raise ValueError(
            "The dataset contains missing values."
        )

    for column in ["request", "category"]:

        if df[column].astype(str).str.strip().eq("").any():

            raise ValueError(
                f"The {column} column contains blank values."
            )

    if len(df) != 90:

        raise ValueError(
            f"Expected exactly 90 requests, but found {len(df)}."
        )

    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != EXPECTED_COUNTS:

        raise ValueError(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df


# ==================================================
# TRAIN AND EVALUATE MODEL
# ==================================================

@st.cache_data
def train_model(csv_contents):

    df = load_data(csv_contents)

    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


# ==================================================
# LOAD DATA AND TRAIN MODEL
# ==================================================

if not DATA_FILE.exists():

    st.error(
        "📁 We couldn't find tickets.csv. "
        "Please place it in the same folder as app.py."
    )

    st.stop()

try:

    csv_contents = DATA_FILE.read_text(encoding="utf-8")

    df = load_data(csv_contents)

    model, accuracy, test_size = train_model(csv_contents)

except (
    ValueError,
    pd.errors.ParserError,
    UnicodeDecodeError
) as error:

    st.error(
        f"⚠️ Dataset error: {error}"
    )

    st.stop()

except Exception:

    st.error(
        "Something went wrong while loading the dataset "
        "or training the model. Please check your CSV file."
    )

    st.stop()


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🎧 HelpDesk AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent support request classification powered by '
    'machine learning.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# DASHBOARD OVERVIEW
# ==================================================

st.markdown(
    '<div class="section-title">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">TOTAL REQUESTS</div>
        <div class="metric-value">90</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TEST ACCURACY</div>
        <div class="metric-value">{accuracy:.1%}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">TEST EXAMPLES</div>
        <div class="metric-value">{test_size}</div>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# CATEGORY DISTRIBUTION
# ==================================================

st.markdown(
    '<div class="section-title">📁 Dataset Categories</div>',
    unsafe_allow_html=True
)

cat1, cat2, cat3 = st.columns(3)

category_cards = [
    (cat1, "💻 Technology", "#2563EB", "Technology"),
    (cat2, "💳 Billing", "#059669", "Billing"),
    (cat3, "🔐 Account Access", "#D97706", "Account Access")
]

for column, name, color, category in category_cards:

    with column:

        st.markdown(f"""
        <div class="category-card">
            <div class="category-name">{name}</div>
            <div class="category-count" style="color:{color}">
                {df['category'].value_counts()[category]}
            </div>
        </div>
        """, unsafe_allow_html=True)


st.caption(
    "The dataset contains 30 fictional requests in each category."
)

st.divider()


# ==================================================
# CLASSIFICATION AREA
# ==================================================

st.markdown(
    '<div class="section-title">🔍 Classify a Support Request</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a customer support request below. "
    "HelpDesk AI will predict the most suitable support category."
)

request_text = st.text_area(
    "Customer Support Request",
    height=170,
    placeholder=(
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications..."
    ),
    key="request_input"
)

classify_button = st.button(
    "🚀 Classify Request",
    type="primary",
    use_container_width=True
)


# ==================================================
# PREDICTION RESULTS
# ==================================================

if classify_button:

    if not request_text.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict(
            [request_text.strip()]
        )[0]

        result_details = {
            "Technology": {
                "icon": "💻",
                "color": "#2563EB",
                "description": "Computer problems, crashes, or slow devices."
            },
            "Billing": {
                "icon": "💳",
                "color": "#059669",
                "description": "Charges, invoices, or refund questions."
            },
            "Account Access": {
                "icon": "🔐",
                "color": "#D97706",
                "description": "Passwords, signing in, or account recovery."
            }
        }

        details = result_details[prediction]

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">
                PREDICTED SUPPORT CATEGORY
            </div>
            <div class="result-value" style="color:{details['color']}">
                {details['icon']} {prediction}
            </div>
            <p style="color:#64748B; margin-top:12px;">
                {details['description']}
            </p>
        </div>
        """, unsafe_allow_html=True)


st.divider()


# ==================================================
# EXAMPLE REQUESTS
# ==================================================

st.markdown(
    '<div class="section-title">💡 Example Requests</div>',
    unsafe_allow_html=True
)

example1, example2, example3 = st.columns(3)

with example1:

    st.markdown("""
    <div class="info-panel">
        <h4 style="color:#2563EB;">💻 Technology</h4>
        My computer keeps restarting without warning.
    </div>
    """, unsafe_allow_html=True)

with example2:

    st.markdown("""
    <div class="info-panel">
        <h4 style="color:#059669;">💳 Billing</h4>
        I was charged twice for the same subscription.
    </div>
    """, unsafe_allow_html=True)

with example3:

    st.markdown("""
    <div class="info-panel">
        <h4 style="color:#D97706;">🔐 Account Access</h4>
        I forgot my password and cannot sign in.
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# HOW IT WORKS
# ==================================================

st.markdown(
    '<div class="section-title">⚙️ How It Works</div>',
    unsafe_allow_html=True
)

with st.container():

    st.markdown("""
    <div class="info-panel">

    **01 — Dataset**

    HelpDesk AI loads 90 fictional support requests from tickets.csv.

    **02 — Data Preparation**

    The dataset is split into 80% training data and 20% testing data.
    Stratification maintains the category proportions.

    **03 — Text Processing**

    TF-IDF converts written support requests into numerical features.

    **04 — Machine Learning**

    Logistic Regression learns patterns from the training examples.

    **05 — Prediction**

    The trained model predicts Technology, Billing, or Account Access
    for a new support request.

    </div>
    """, unsafe_allow_html=True)


# ==================================================
# MODEL PERFORMANCE EXPLANATION
# ==================================================

with st.expander("📈 Understanding Model Accuracy"):

    st.write(
        f"The model achieved {accuracy:.1%} accuracy on "
        f"{test_size} fictional test examples."
    )

    st.write(
        "Accuracy measures how often the model correctly classified "
        "the fictional test data. It does not measure confidence "
        "in an individual prediction."
    )

    st.write(
        "Because this model uses a small fictional dataset, "
        "its predictions may not generalize to real customer requests."
    )


# ==================================================
# DISCLAIMER AND FOOTER
# ==================================================

st.divider()

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.markdown("""
<div class="footer">
    HelpDesk AI | Beginner Machine Learning Project<br>
    Built with Streamlit, Pandas and Scikit-learn
</div>
""", unsafe_allow_html=True)
