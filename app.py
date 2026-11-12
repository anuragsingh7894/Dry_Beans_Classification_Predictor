import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import html

# =========================================================
# BeanIQ | AI Dry Bean Classifier
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_bean_classifier.pkl"
PREPROCESSING_PATH = BASE_DIR / "bean_preprocessing.pkl"
HERO_PATH = BASE_DIR / "bean_iq_hero.png"
GITHUB_URL = "https://github.com/"  # Replace with your repository URL.

st.set_page_config(
    page_title="BeanIQ | AI Bean Classifier",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------- Styling -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #061411;
    --panel: rgba(13, 34, 30, .82);
    --line: rgba(72, 229, 163, .20);
    --muted: #a7bdb5;
    --green: #42e69b;
    --green2: #19b978;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    color: #f4fff9;
    background:
      radial-gradient(ellipse at 7% 0%, rgba(12,110,77,.30), transparent 34%),
      radial-gradient(ellipse at 100% 75%, rgba(8,95,73,.20), transparent 38%),
      #061411;
}
header, footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 1450px; padding-top: 1.1rem; padding-bottom: 3rem; }
section[data-testid="stSidebar"] { background: #071b16; }
div[data-testid="stMarkdownContainer"] p { color: var(--muted); }
.brand { display:flex; align-items:center; gap:12px; padding: 4px 0 12px; }
.brand-icon { font-size:36px; line-height:1; filter: drop-shadow(0 0 12px rgba(66,230,155,.35)); }
.brand-name { color:#f4fff9; font-size:28px; font-weight:800; letter-spacing:-1px; line-height:1.05; }
.brand-sub { color:#a9c2b7; font-size:12px; letter-spacing:.3px; }
.topline { border-bottom:1px solid rgba(94,221,169,.12); margin-bottom: 26px; }
.eyebrow {
 display:inline-block; border:1px solid rgba(66,230,155,.55);
 background:rgba(22,117,78,.18); color:#65f0b1; border-radius:30px;
 padding:7px 15px; font-size:12px; font-weight:700; letter-spacing:1px;
}
.hero-title { font-size: clamp(42px, 5vw, 70px); line-height:1.02; font-weight:800;
 letter-spacing:-2.8px; color:#f7fff9; margin:18px 0 16px; }
.hero-title span { color:#4be7a2; }
.hero-copy { font-size:18px; line-height:1.6; max-width:570px; color:#c0d1c9; }
.metric {
 background:linear-gradient(145deg, rgba(24,57,50,.88), rgba(11,31,29,.92));
 border:1px solid rgba(84,205,161,.22); border-radius:16px; padding:16px 12px;
 min-height:100px; text-align:center;
}
.metric-icon { font-size:25px; color:#50e8a6; }
.metric-value { color:#f2fff8; font-size:15px; font-weight:700; margin-top:7px; }
.hero-image img { border-radius:22px; border:1px solid rgba(105,238,185,.28); box-shadow:0 18px 60px rgba(0,0,0,.34); }
.panel {
 background:linear-gradient(145deg, rgba(15,42,35,.92), rgba(8,25,23,.96));
 border:1px solid var(--line); border-radius:18px; padding:20px 22px; margin:14px 0;
}
.section-kicker { color:#4be7a2; font-size:11px; font-weight:800; letter-spacing:1.7px; }
.section-heading { color:#f2fff8; font-size:22px; font-weight:800; margin:4px 0 2px; }
.section-copy { color:#9fb9ad; font-size:13px; }
div[data-testid="stNumberInput"] label, div[data-testid="stSlider"] label {
 color:#d5e8df !important; font-size:13px !important; font-weight:600 !important;
}
div[data-testid="stNumberInput"] input {
 background:#0b211c !important; color:#f5fff9 !important;
 border:1px solid rgba(104,194,157,.28) !important; border-radius:10px !important;
}
div[data-testid="stNumberInput"] button {
 background:#15382d !important; color:#baf7d8 !important;
}
.stButton > button, .stFormSubmitButton > button {
 border-radius:12px !important; font-weight:800 !important; min-height:48px;
 border:1px solid rgba(87,239,171,.35) !important;
 transition:all .2s ease;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button {
 background:linear-gradient(100deg,#43eaa2,#22c77e) !important;
 color:#042117 !important; border:0 !important;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {
 box-shadow:0 0 25px rgba(66,230,155,.28); transform:translateY(-1px);
}
div[data-testid="stAlert"] { border-radius:12px; }
.result-box {
 background:linear-gradient(135deg,rgba(23,111,77,.34),rgba(11,43,35,.92));
 border:1px solid rgba(75,231,162,.55); border-radius:18px; padding:26px;
 text-align:center; margin-top:20px; box-shadow:0 0 35px rgba(48,204,135,.10);
}
.result-label { color:#5af0ad; font-size:12px; font-weight:800; letter-spacing:2px; }
.result-name { color:#fff; font-size:clamp(30px,4vw,44px); font-weight:800; margin:10px 0 5px; }
.footer { border-top:1px solid rgba(94,221,169,.13); margin-top:55px; padding-top:20px;
 text-align:center; color:#77958a; font-size:12px; }
div[data-testid="stTabs"] button { color:#b5c9c0; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#4be7a2; }
@media(max-width: 750px) {
 .block-container { padding-left:1rem; padding-right:1rem; }
 .hero-title { letter-spacing:-1.5px; }
 .hero-copy { font-size:16px; }
}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Model -----------------------------
@st.cache_resource
def load_model():
    # The uploaded classifier is already a Pipeline with its own StandardScaler.
    # Do not apply the separate scaler.pkl before calling this pipeline.
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_preprocessing():
    # Preferred: exact bounds and transform metadata exported by the fixed notebook.
    if PREPROCESSING_PATH.exists():
        return joblib.load(PREPROCESSING_PATH)

    # Fallback for users who have not rerun the notebook export cell yet.
    # The existing uploaded model was trained after log1p on ShapeFactor4.
    return {
        "feature_order": FEATURE_ORDER,
        "log1p_features": ["ShapeFactor4"],
        "lower_bounds": None,
        "upper_bounds": None,
    }

try:
    model = load_model()
    preprocessing = load_preprocessing()
    model_loaded = True
    model_error = None
except Exception as exc:
    model = None
    preprocessing = None
    model_loaded = False
    model_error = str(exc)

# IMPORTANT: Exact training feature names and order from the uploaded model.
FEATURE_ORDER = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]

FEATURE_GROUPS = {
    "Geometric measurements": {
        "description": "Physical size and boundary measurements of the bean.",
        "features": [
            ("Area", "Area", "Pixel area of the bean"),
            ("Perimeter", "Perimeter", "Length of the bean boundary"),
            ("MajorAxisLength", "Major axis length", "Length of the longest axis"),
            ("MinorAxisLength", "Minor axis length", "Length of the shortest axis"),
            ("ConvexArea", "Convex area", "Area of the bean's convex hull"),
            ("EquivDiameter", "Equivalent diameter", "Diameter of a circle with equal area"),
        ],
    },
    "Shape characteristics": {
        "description": "Ratios and geometric properties describing bean shape.",
        "features": [
            ("AspectRation", "Aspect ratio", "Major axis divided by minor axis"),
            ("Eccentricity", "Eccentricity", "Ellipse eccentricity"),
            ("Extent", "Extent", "Bean area divided by its bounding-box area"),
            ("Solidity", "Solidity", "Area divided by convex area"),
            ("roundness", "Roundness", "Circularity-related shape measure"),
            ("Compactness", "Compactness", "Compactness descriptor"),
        ],
    },
    "Shape factors": {
        "description": "Additional mathematical descriptors used by the classifier.",
        "features": [
            ("ShapeFactor1", "Shape factor 1", "Shape factor descriptor 1"),
            ("ShapeFactor2", "Shape factor 2", "Shape factor descriptor 2"),
            ("ShapeFactor3", "Shape factor 3", "Shape factor descriptor 3"),
            ("ShapeFactor4", "Shape factor 4", "Shape factor descriptor 4"),
        ],
    },
}

# ----------------------------- Navigation -----------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"

def go_to(page):
    st.session_state.page = page

nav_left, nav_home, nav_predict, nav_how, nav_about, nav_github = st.columns([3.2, 1, 1, 1.35, 1, 1.15])
with nav_left:
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">🫘</div>
      <div><div class="brand-name">BeanIQ</div><div class="brand-sub">AI Bean Classifier</div></div>
    </div>
    """, unsafe_allow_html=True)
with nav_home:
    st.button("Home", use_container_width=True, type="primary" if st.session_state.page == "Home" else "secondary", on_click=go_to, args=("Home",))
with nav_predict:
    st.button("Predict", use_container_width=True, type="primary" if st.session_state.page == "Predict" else "secondary", on_click=go_to, args=("Predict",))
with nav_how:
    st.button("How it works", use_container_width=True, type="primary" if st.session_state.page == "How It Works" else "secondary", on_click=go_to, args=("How It Works",))
with nav_about:
    st.button("About", use_container_width=True, type="primary" if st.session_state.page == "About" else "secondary", on_click=go_to, args=("About",))
with nav_github:
    st.link_button("⌘ GitHub", GITHUB_URL, use_container_width=True)
st.markdown('<div class="topline"></div>', unsafe_allow_html=True)

# ----------------------------- Home -----------------------------
if st.session_state.page == "Home":
    left, right = st.columns([1.02, 1.25], gap="large")
    with left:
        st.markdown('<span class="eyebrow">✦ &nbsp; AI-POWERED CLASSIFICATION</span>', unsafe_allow_html=True)
        st.markdown('<div class="hero-title">Dry Bean<br><span>Classification</span><br>Predictor</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-copy">Identify the variety of dry beans using machine learning and geometric features. Enter the measurements and let BeanIQ classify your bean.</div>', unsafe_allow_html=True)
        st.write("")
        m1, m2 = st.columns(2)
        with m1:
            st.markdown('<div class="metric"><div class="metric-icon">◎</div><div class="metric-value">Machine Learning</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="metric"><div class="metric-icon">ϟ</div><div class="metric-value">Fast Prediction</div></div>', unsafe_allow_html=True)
        st.write("")
        m3, m4 = st.columns(2)
        with m3:
            st.markdown('<div class="metric"><div class="metric-icon">▥</div><div class="metric-value">16 Features</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown('<div class="metric"><div class="metric-icon">✧</div><div class="metric-value">7 Bean Classes</div></div>', unsafe_allow_html=True)
        st.write("")
        st.button("✦  Predict Bean Type   →", type="primary", use_container_width=True, on_click=go_to, args=("Predict",))
        if not model_loaded:
            st.error(f"Model could not be loaded: {model_error}")
    with right:
        if HERO_PATH.exists():
            st.image(str(HERO_PATH), use_container_width=True)
        else:
            st.markdown("""
            <div class="panel" style="min-height:420px;display:flex;align-items:center;justify-content:center;text-align:center">
              <div><div style="font-size:90px">🫘</div><h2 style="color:#eafff3">BeanIQ</h2>
              <p>Dry bean classification powered by machine learning</p></div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="footer">BEANIQ · INTELLIGENT BEAN CLASSIFICATION<br>Built with Python · Scikit-learn · Streamlit</div>', unsafe_allow_html=True)

# ----------------------------- Prediction -----------------------------
elif st.session_state.page == "Predict":
    st.markdown('<span class="eyebrow">01 / CLASSIFICATION WORKSPACE</span>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading" style="font-size:32px;margin-top:12px">Bean measurements</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">Enter all 16 geometric features. Use measurements from your dataset or image-processing workflow.</div>', unsafe_allow_html=True)

    if not model_loaded:
        st.error(f"Model could not be loaded: {model_error}")
    else:
        values = {}
        with st.form("beaniq_prediction_form"):
            for group_name, group in FEATURE_GROUPS.items():
                st.markdown(f"""
                <div class="panel">
                  <div class="section-kicker">FEATURE GROUP</div>
                  <div class="section-heading">{html.escape(group_name)}</div>
                  <div class="section-copy">{html.escape(group['description'])}</div>
                </div>
                """, unsafe_allow_html=True)
                features = group["features"]
                for start in range(0, len(features), 2):
                    cols = st.columns(2, gap="large")
                    for offset, col in enumerate(cols):
                        idx = start + offset
                        if idx >= len(features):
                            continue
                        key, label, help_text = features[idx]
                        with col:
                            values[key] = st.number_input(
                                label,
                                min_value=0.0,
                                value=0.0,
                                step=0.01,
                                format="%.6f",
                                help=help_text,
                                key=f"input_{key}",
                            )
            st.write("")
            predict_clicked = st.form_submit_button("✦  Predict Bean Variety", type="primary", use_container_width=True)

        if predict_clicked:
            if any(v <= 0 for v in values.values()):
                st.warning("Please enter a positive value for all 16 measurements before predicting.")
            else:
                try:
                    input_df = pd.DataFrame([[values[name] for name in FEATURE_ORDER]], columns=FEATURE_ORDER)

                    # Match the notebook's training preprocessing:
                    # 1) IQR clipping with the saved training bounds
                    # 2) log1p on ShapeFactor4
                    # 3) StandardScaler inside the fitted model Pipeline
                    model_input = input_df.copy()

                    if preprocessing.get("lower_bounds") is not None and preprocessing.get("upper_bounds") is not None:
                        lower = pd.Series(preprocessing["lower_bounds"])
                        upper = pd.Series(preprocessing["upper_bounds"])
                        model_input = model_input.clip(lower=lower, upper=upper, axis=1)

                    for feature in preprocessing["log1p_features"]:
                        model_input[feature] = __import__("numpy").log1p(model_input[feature])

                    predicted_class = str(model.predict(model_input)[0])
                    st.session_state.last_prediction = predicted_class
                    st.session_state.last_input = input_df
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        if st.session_state.get("last_prediction"):
            st.markdown(f"""
            <div class="result-box">
              <div class="result-label">✦ PREDICTION COMPLETE</div>
              <div class="result-name">{html.escape(st.session_state.last_prediction)}</div>
              <div style="color:#b5d5c6;font-size:14px">Bean variety identified by your trained classifier.</div>
            </div>
            """, unsafe_allow_html=True)
            st.caption("Note: This SVC model does not expose calibrated class probabilities, so a confidence percentage is intentionally not shown.")
            if st.button("Clear prediction", use_container_width=False):
                st.session_state.pop("last_prediction", None)
                st.session_state.pop("last_input", None)
                st.rerun()

# ----------------------------- How It Works -----------------------------
elif st.session_state.page == "How It Works":
    st.markdown('<span class="eyebrow">02 / THE PROCESS</span>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading" style="font-size:32px;margin-top:12px">How BeanIQ works</div>', unsafe_allow_html=True)
    st.markdown("BeanIQ uses geometric measurements to classify a dry bean into one of the seven classes learned by your trained model.")
    steps = [
        ("01", "Measure", "Collect the 16 geometric and shape measurements for the bean."),
        ("02", "Preprocess", "The app applies the saved IQR bounds and log1p transformation; the trained pipeline then applies StandardScaler."),
        ("03", "Classify", "The fitted SVC model predicts the most likely bean class."),
        ("04", "Display", "BeanIQ displays the predicted bean variety."),
    ]
    for number, title, desc in steps:
        st.markdown(f"""
        <div class="panel" style="display:flex;gap:18px;align-items:center">
          <div style="font-size:24px;font-weight:800;color:#4be7a2;min-width:48px">{number}</div>
          <div><div class="section-heading">{title}</div><div class="section-copy">{desc}</div></div>
        </div>
        """, unsafe_allow_html=True)

# ----------------------------- About -----------------------------
elif st.session_state.page == "About":
    st.markdown('<span class="eyebrow">03 / ABOUT THE PROJECT</span>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading" style="font-size:32px;margin-top:12px">About BeanIQ</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <div class="section-heading">AI-powered dry bean classification</div>
      <p>BeanIQ is a machine-learning application that predicts a dry bean variety from 16 numerical features describing its size and shape.</p>
      <p>The supplied model is a Scikit-learn Pipeline containing a StandardScaler and an SVC classifier. The app also loads the saved training-time IQR bounds and log1p feature list so prediction preprocessing matches training. The model's seven output classes are BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, and SIRA.</p>
      <p>For reliable predictions, provide measurements in the same units and feature definitions used when the model was trained.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="footer">BEANIQ · AI BEAN CLASSIFIER &nbsp; | &nbsp; PYTHON · SCIKIT-LEARN · STREAMLIT</div>', unsafe_allow_html=True)
