"""Custom CSS and styling helpers for the NeuroSense dashboard."""

import streamlit as st

CLASS_DESCRIPTIONS = {
    "Normal": "Healthy bearing with smooth baseline vibration and no localized defect.",
    "Inner_Race": "Localized spall/defect on the rotating inner raceway producing periodic high-frequency impacts.",
    "Ball": "Rolling element (ball) surface defect generating modulated impacts at ball spin frequency.",
    "Outer_Race": "Stationary outer raceway defect producing consistent load-zone impact harmonics.",
}

CLASS_COLORS = {
    "Normal": "#10b981",
    "Inner_Race": "#ef4444",
    "Ball": "#f59e0b",
    "Outer_Race": "#3b82f6",
}


def apply_custom_styles() -> None:
    """Inject modern academic-grade UI styling into Streamlit."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .ns-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
            color: #f8fafc;
            padding: 1.6rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        }
        .ns-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #ffffff;
        }
        .ns-hero p {
            margin: 0;
            font-size: 1rem;
            color: #dbeafe;
        }
        .ns-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .ns-card h4 {
            margin: 0 0 0.35rem 0;
            color: #0f172a;
            font-size: 1rem;
        }
        .ns-card p {
            margin: 0;
            color: #475569;
            font-size: 0.9rem;
            line-height: 1.45;
        }
        .ns-badge {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render a consistent header banner."""
    st.markdown(
        f"""
        <div class="ns-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
