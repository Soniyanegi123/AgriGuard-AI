"""AgriGuard AI - Main Streamlit Application Entry Point."""

import streamlit as st

from database.db import DatabaseError, init_db
from models.predict import ModelUnavailableError, is_model_available, load_trained_model
from pages import about, analytics, detection, history, home
from utils.helpers import DEFAULT_CONFIDENCE_THRESHOLD, PROJECT_ROOT

LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"

st.set_page_config(
    page_title="AgriGuard AI | Plant Disease Detection",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F6F9F6;
                color: #1B2E1E;
            }
            [data-testid="stSidebar"] {
                background-color: #1B4332;
                color: #FFFFFF;
            }
            [data-testid="stSidebar"] * {
                color: #FFFFFF;
            }
            [data-testid="stSidebar"] .stRadio label {
                font-size: 0.96rem;
                padding: 0.25rem 0;
            }
            .ag-card {
                background-color: #FFFFFF;
                border: 1px solid #D8E6DB;
                border-radius: 10px;
                padding: 1.25rem 1.4rem;
                margin-bottom: 1rem;
            }
            .ag-kpi-label {
                font-size: 0.82rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #4D6B53;
                margin-bottom: 0.25rem;
            }
            .ag-kpi-value {
                font-size: 1.9rem;
                font-weight: 700;
                color: #1B4332;
                line-height: 1.2;
            }
            .ag-banner {
                background-color: #1B4332;
                color: #FFFFFF;
                padding: 1.75rem 2rem;
                border-radius: 12px;
                margin-bottom: 1.25rem;
            }
            .ag-banner h1 {
                color: #FFFFFF;
                margin: 0 0 0.35rem 0;
                font-size: 2rem;
            }
            .ag-banner p {
                color: #D8F3DC;
                margin: 0;
                font-size: 1.05rem;
            }
            .ag-badge-healthy {
                display: inline-block;
                background-color: #E8F5E9;
                color: #1B5E20;
                border: 1px solid #81C784;
                padding: 0.28rem 0.75rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.88rem;
            }
            .ag-badge-disease {
                display: inline-block;
                background-color: #FDECEA;
                color: #9A1B1B;
                border: 1px solid #E57373;
                padding: 0.28rem 0.75rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.88rem;
            }
            .ag-badge-uncertain {
                display: inline-block;
                background-color: #FFF8E1;
                color: #8D6E00;
                border: 1px solid #FFD54F;
                padding: 0.28rem 0.75rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.88rem;
            }
            .stButton > button[kind="primary"] {
                background-color: #2D6A4F;
                border-color: #2D6A4F;
                color: #FFFFFF;
            }
            .stButton > button[kind="primary"]:hover {
                background-color: #1B4332;
                border-color: #1B4332;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model():
    """Load the trained CNN model once per Streamlit server lifecycle."""
    return load_trained_model()


def main() -> None:
    inject_custom_css()

    try:
        init_db()
    except DatabaseError as exc:
        st.error(f"Database initialization error: {exc}")

    model = None
    class_names: list[str] = []
    model_error: str | None = None
    if is_model_available():
        try:
            model, class_names = get_cached_model()
        except ModelUnavailableError as exc:
            model_error = str(exc)
    else:
        model_error = (
            "No trained CNN model found in `trained_model/`. "
            "Follow the training instructions in README.md to generate `plant_disease_cnn.keras` "
            "and `class_names.json`."
        )

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Home"

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=72)
        st.markdown("### AgriGuard AI")
        st.caption("Detect Early. Protect Crops. Improve Agriculture.")
        st.divider()

        pages = ["Home", "Disease Detection", "Prediction History", "Analytics", "About"]
        selected = st.radio(
            "Navigation",
            options=pages,
            index=pages.index(st.session_state["nav_page"]),
            key="sidebar_nav_radio",
        )
        st.session_state["nav_page"] = selected

        st.divider()
        st.markdown("**Model Status**")
        if model is not None:
            st.success(f"Loaded ({len(class_names)} classes)")
        else:
            st.warning("Model unavailable")

        confidence_threshold = st.slider(
            "Uncertainty Threshold (%)",
            min_value=30,
            max_value=95,
            value=int(DEFAULT_CONFIDENCE_THRESHOLD),
            step=5,
            help="Predictions below this confidence score are flagged as Uncertain.",
        )

    if selected == "Home":
        home.render(model_loaded=model is not None, class_names=class_names)
    elif selected == "Disease Detection":
        detection.render(
            model=model,
            class_names=class_names,
            model_error=model_error,
            confidence_threshold=float(confidence_threshold),
        )
    elif selected == "Prediction History":
        history.render()
    elif selected == "Analytics":
        analytics.render()
    elif selected == "About":
        about.render(class_names=class_names)


if __name__ == "__main__":
    main()
