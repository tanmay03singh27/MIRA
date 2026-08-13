"""
app.py
======
MIRA — Multimodal Intelligent Risk Assessment
Main Streamlit entry point.

This file owns:
    - page config
    - sidebar navigation
    - shared session state
    - top-level disclaimer banner

The actual page content lives in pages/dashboard.py and pages/about.py,
plus the "Multimodal Analysis" and "Results" views defined below (kept
in this file since they share tightly-coupled session state, but they
delegate all real work to the services/ layer).
"""

import streamlit as st

from utils.constants import APP_NAME, APP_SUBTITLE, APP_TAGLINE, DISCLAIMER_TEXT
from utils.preprocessing import (
    load_image_from_bytes,
    save_temp_audio,
    validate_audio_extension,
)
from utils.constants import UPLOADS_IMAGES_DIR, UPLOADS_AUDIO_DIR

from services.face_service import predict_face, load_face_model
from services.audio_service import predict_audio, load_audio_model, load_audio_scaler
from services.tabular_service import predict_tabular, load_tabular_model
from services.fusion_service import fuse_predictions

from pages import dashboard, about


# ----------------------------------------------------------------------
# Page config — must be the first Streamlit call
# ----------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SUBTITLE}",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------
# Shared CSS — modern, minimal, "serious AI healthcare hackathon product"
# ----------------------------------------------------------------------
def inject_global_css():
    st.markdown(
        """
        <style>
        .mira-disclaimer {
            background-color: #fff4e5;
            border: 1px solid #f0b429;
            border-radius: 10px;
            padding: 0.9rem 1.2rem;
            margin-bottom: 1.2rem;
            font-size: 0.92rem;
            color: #6b4a00;
        }
        .mira-card {
            background-color: #ffffff;
            border: 1px solid #e6e8ec;
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 2px 10px rgba(20, 20, 43, 0.04);
            margin-bottom: 1rem;
        }
        .mira-metric-label {
            font-size: 0.85rem;
            color: #6b7280;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .mira-status-dot-on {
            color: #16a34a;
            font-size: 1.1rem;
        }
        .mira-status-dot-off {
            color: #9ca3af;
            font-size: 1.1rem;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid #e6e8ec;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer():
    st.markdown(
        f"""<div class="mira-disclaimer">⚠️ <strong>{DISCLAIMER_TEXT}</strong></div>""",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Session state initialization
# ----------------------------------------------------------------------
def init_session_state():
    defaults = {
        "nav_page": "🏠 Dashboard",
        "image_bytes": None,
        "image_name": None,
        "audio_bytes": None,
        "audio_name": None,
        "behavioral_data": {},
        "face_result": None,
        "audio_result": None,
        "tabular_result": None,
        "fusion_result": None,
        "analysis_ran": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ----------------------------------------------------------------------
# Model status panel (used on the sidebar and dashboard)
# ----------------------------------------------------------------------
def get_model_status():
    face_model = load_face_model()
    audio_model = load_audio_model()
    audio_scaler = load_audio_scaler()
    tabular_model = load_tabular_model()

    status = {}
    status["Facial Model"] = "READY" if face_model is not None else "FAILED"

    if audio_model is None and audio_scaler is None:
        status["Audio Model"] = "FAILED"
    elif audio_model is None or audio_scaler is None:
        status["Audio Model"] = "BLOCKED"
    else:
        status["Audio Model"] = "READY"

    status["Audio Scaler"] = "READY" if audio_scaler is not None else "FAILED"

    if tabular_model is None:
        status["Tabular Model"] = "FAILED"
    else:
        status["Tabular Model"] = "LOADED — waiting for required inputs"

    return status


def render_model_status_sidebar():
    status = get_model_status()
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model Status**")
    for name, state in status.items():
        if state == "READY":
            dot = "🟢"
        elif state == "LOADED":
            dot = "🟡"
        elif state == "BLOCKED":
            dot = "🟠"
        else:
            dot = "🔴"
        st.sidebar.markdown(f"{dot} {name} — {state}")


# ----------------------------------------------------------------------
# Multimodal Analysis page
# ----------------------------------------------------------------------
def render_multimodal_analysis():
    st.title("🧠 Multimodal Analysis")
    render_disclaimer()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="mira-card">', unsafe_allow_html=True)
        st.subheader("📷 Facial Signal")
        image_file = st.file_uploader(
            "Upload a face image", type=["jpg", "jpeg", "png"], key="image_uploader"
        )
        if image_file is not None:
            st.session_state["image_bytes"] = image_file.getvalue()
            st.session_state["image_name"] = image_file.name
            try:
                preview = load_image_from_bytes(st.session_state["image_bytes"])
                st.image(preview, caption=image_file.name, use_container_width=True)
            except ValueError as exc:
                st.error(f"Could not preview image: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="mira-card">', unsafe_allow_html=True)
        st.subheader("🎙️ Voice Signal")
        audio_file = st.file_uploader(
            "Upload an audio clip",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
            key="audio_uploader",
        )
        if audio_file is not None:
            st.session_state["audio_bytes"] = audio_file.getvalue()
            st.session_state["audio_name"] = audio_file.name
            st.audio(audio_file)
            st.caption(f"File: {audio_file.name}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="mira-card">', unsafe_allow_html=True)
    st.subheader("📋 Mental Health Questionnaire")
    st.caption(
        "Enter scores from standardized mental health questionnaires and daily behavioral indicators. "
        "These are used only for screening assessment purposes."
    )
    q1, q2, q3 = st.columns(3)
    with q1:
        depression_score = st.slider(
            "Depression Score (0-42)", 0, 42, 21,
            help="PHQ-9 or similar scale (0=minimal, 42=severe)"
        )
    with q2:
        anxiety_score = st.slider(
            "Anxiety Score (0-42)", 0, 42, 21,
            help="GAD-7 or similar scale (0=minimal, 42=severe)"
        )
    with q3:
        stress_score = st.slider(
            "Stress Score (0-56)", 0, 56, 28,
            help="PSS or similar scale (0=minimal, 56=severe)"
        )

    st.markdown("**Daily Behavioral Indicators**")
    b1, b2, b3 = st.columns(3)
    with b1:
        sleep_quality = st.slider("Sleep quality (0-10)", 0, 10, 7,
            help="Subjective sleep quality rating")
    with b2:
        social_engagement = st.slider("Social engagement (0-10)", 0, 10, 5,
            help="Level of social interaction")
    with b3:
        daily_app_usage = st.slider("Daily app usage (minutes)", 0, 480, 120,
            help="Average daily app usage in minutes")

    b4, b5, b6 = st.columns(3)
    with b4:
        typing_speed = st.slider("Typing speed (WPM)", 0, 120, 40,
            help="Average typing speed in words per minute")
    with b5:
        session_frequency = st.slider("Session frequency (per day)", 0, 50, 8,
            help="Number of sessions per day")
    with b6:
        idle_time = st.slider("Idle time (minutes)", 0, 180, 30,
            help="Average idle time per session in minutes")

    st.session_state["behavioral_data"] = {
        "Depression_Score": depression_score,
        "Anxiety_Score": anxiety_score,
        "Stress_Score": stress_score,
        "Sleep_Quality": sleep_quality,
        "Social_Engagement": social_engagement,
        "Daily_App_Usage_Min": daily_app_usage,
        "Typing_Speed_WPM": typing_speed,
        "Session_Frequency": session_frequency,
        "Idle_Time_Min": idle_time,
    }
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Input Summary")
    summary_cols = st.columns(3)
    summary_cols[0].metric(
        "Image", "Uploaded" if st.session_state["image_bytes"] else "Not provided"
    )
    summary_cols[1].metric(
        "Audio", "Uploaded" if st.session_state["audio_bytes"] else "Not provided"
    )
    summary_cols[2].metric("Behavioral inputs", "Provided")

    st.markdown("&nbsp;", unsafe_allow_html=True)
    if st.button("🔍 ANALYZE", type="primary", use_container_width=True):
        run_analysis()
        st.session_state["nav_page"] = "📊 Results"
        st.rerun()


def run_analysis():
    """
    Orchestrates: Face -> face_service, Audio -> audio_service,
    Tabular -> tabular_service, All results -> fusion_service.
    Every step is wrapped so a single failed modality never blocks
    the others or crashes the app.
    """
    face_result = None
    audio_result = None
    tabular_result = None

    # Facial
    if st.session_state["image_bytes"]:
        try:
            image = load_image_from_bytes(st.session_state["image_bytes"])
            face_result = predict_face(image)
        except Exception:
            st.session_state["face_error"] = (
                "Could not analyze the uploaded image. It may be corrupted "
                "or in an unsupported format."
            )

    # Audio
    if st.session_state["audio_bytes"] and st.session_state["audio_name"]:
        try:
            validate_audio_extension(st.session_state["audio_name"])
            audio_path = save_temp_audio(
                st.session_state["audio_bytes"],
                st.session_state["audio_name"],
                UPLOADS_AUDIO_DIR,
            )
            audio_result = predict_audio(audio_path)
        except Exception:
            st.session_state["audio_error"] = (
                "Could not analyze the uploaded audio. It may be corrupted "
                "or in an unsupported format."
            )

    # Tabular (always available — sliders always have values)
    try:
        tabular_result = predict_tabular(st.session_state["behavioral_data"])
    except Exception:
        st.session_state["tabular_error"] = "Could not process behavioral inputs."

    fusion_result = fuse_predictions(face_result, audio_result, tabular_result)

    st.session_state["face_result"] = face_result
    st.session_state["audio_result"] = audio_result
    st.session_state["tabular_result"] = tabular_result
    st.session_state["fusion_result"] = fusion_result
    st.session_state["analysis_ran"] = True


# ----------------------------------------------------------------------
# Results page
# ----------------------------------------------------------------------
def render_results():
    from pages import results as results_page

    results_page.render(st.session_state)


# ----------------------------------------------------------------------
# Main router
# ----------------------------------------------------------------------
def main():
    inject_global_css()
    init_session_state()

    st.sidebar.markdown(f"## 🧠 {APP_NAME}")
    st.sidebar.caption(APP_TAGLINE)

    nav_options = ["🏠 Dashboard", "🧠 Multimodal Analysis", "📊 Results", "ℹ️ About MIRA"]
    st.session_state["nav_page"] = st.sidebar.radio(
        "Navigate",
        nav_options,
        index=nav_options.index(st.session_state["nav_page"])
        if st.session_state["nav_page"] in nav_options
        else 0,
        label_visibility="collapsed",
    )

    render_model_status_sidebar()

    page = st.session_state["nav_page"]

    if page == "🏠 Dashboard":
        dashboard.render(st.session_state, get_model_status, render_disclaimer)
    elif page == "🧠 Multimodal Analysis":
        render_multimodal_analysis()
    elif page == "📊 Results":
        render_results()
    elif page == "ℹ️ About MIRA":
        about.render()
    else:
        # A stale session value should never leave the main area blank.
        st.session_state["nav_page"] = "🏠 Dashboard"
        st.rerun()


if __name__ == "__main__":
    main()
