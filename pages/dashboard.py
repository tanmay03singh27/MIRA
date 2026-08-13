"""MIRA home/dashboard view."""
import streamlit as st
from utils.constants import APP_NAME, APP_SUBTITLE, APP_TAGLINE


def render(session_state, get_model_status_fn, render_disclaimer_fn):
    st.title(APP_NAME)
    st.caption(f"{APP_SUBTITLE} — {APP_TAGLINE}")
    render_disclaimer_fn()
    st.write("Use the sidebar to run facial analysis, voice analysis, or the score-based questionnaire assessment. Multimodal Results presents available outputs as separate evidence sources.")
    if st.button("Start facial analysis", type="primary"):
        # Keep this value aligned with the sidebar/router option in app.py.
        st.session_state["nav_page"] = "🧠 Multimodal Analysis"
        st.rerun()
    st.subheader("Architecture")
    st.code("Face image → face service → facial emotion\nAudio → audio service → audio emotion\nQuestionnaire → tabular service → score-based assessment\nIndependent outputs → evidence summary (not a learned fusion model)")
    st.subheader("Model status")
    status = get_model_status_fn()
    cols = st.columns(len(status))
    for column, (name, state) in zip(cols, status.items()):
        column.metric(name, state)
