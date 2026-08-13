"""Evidence-only results view for independent MIRA model outputs."""
import streamlit as st
import plotly.graph_objects as go


def _chart(title, values):
    if not values:
        return
    fig = go.Figure(go.Bar(x=list(values), y=list(values.values())))
    fig.update_layout(title=title, yaxis_range=[0, 1], height=300, margin=dict(t=45, b=25))
    st.plotly_chart(fig, use_container_width=True)


def _render_modality(title, result, label_key, chart_title):
    st.subheader(title)
    if not result:
        st.caption("No result available for this modality.")
    elif result.get("error"):
        st.warning(result["error"])
    else:
        st.success(f"Model output: {result[label_key]}")
        if result.get("confidence") is not None:
            st.caption(f"Model probability for selected class: {result['confidence']:.1%}")
        _chart(chart_title, result.get("probabilities"))
        if result.get("decision_scores"):
            st.caption("SVM decision scores (not probabilities)")
            st.json(result["decision_scores"])


def render(state):
    st.title("Multimodal Results")
    if not state.get("analysis_ran"):
        st.info("Run one or more analyses to view their independent evidence here.")
        return

    st.markdown("### FACIAL ANALYSIS")
    _render_modality("Facial analysis", state.get("face_result"), "emotion", "Facial emotion probabilities")

    st.markdown("### AUDIO ANALYSIS")
    _render_modality("Voice analysis", state.get("audio_result"), "emotion", "Voice emotion probabilities")

    st.markdown("### TABULAR ANALYSIS")
    tabular = state.get("tabular_result")
    if tabular and not tabular.get("error"):
        st.success(f"Assessment output: {tabular['predicted_class']}")
        st.caption("This score-based questionnaire assessment is not a medical diagnosis.")
        _chart("Assessment probabilities", tabular.get("probabilities"))
    elif tabular:
        st.warning(tabular["error"])
    else:
        st.caption("No questionnaire assessment is available.")

    fusion = state.get("fusion_result") or {}
    st.markdown("---")
    st.subheader("EVIDENCE SUMMARY")
    st.info(fusion.get("evidence_summary", "No evidence summary available."))
    for item in fusion.get("evidence", []):
        st.markdown(f"- **{item['modality']}**: {item['result']}")
    st.caption("MIRA does not use a learned multimodal fusion model; it displays independent model outputs together.")
    st.caption("Research prototype — not a medical diagnosis.")
