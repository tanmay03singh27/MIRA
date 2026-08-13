"""About MIRA."""
import streamlit as st
from utils.constants import APP_NAME, DISCLAIMER_TEXT


def render():
    st.title(f"About {APP_NAME}")
    st.markdown("""
MIRA is a research prototype for viewing independent facial-emotion, audio-emotion, and questionnaire-model outputs in one place.

It does not have a trained multimodal fusion model. Because the project has no dataset that pairs a person's face, voice, and questionnaire data, the results screen presents each available output as separate evidence.

The questionnaire output is explicitly a **score-based mental-health assessment**, not an independent medical diagnosis. Missing models, unsupported data, and unverified preprocessing produce a clear error instead of a fabricated result.
""")
    st.warning(DISCLAIMER_TEXT)
