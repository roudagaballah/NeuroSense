"""Short About section."""
import streamlit as st


def render_about_page() -> None:
    st.write("NeuroSense reads bearing vibration signals and classifies them to support maintenance decisions.")
    st.caption("Built with PyTorch, Streamlit and Three.js.")
