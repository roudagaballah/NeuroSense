"""Navy Blue + Warm Beige visual identity and shared chart styling for NeuroSense."""

import matplotlib.pyplot as plt
import streamlit as st

NAVY = "#172B46"
NAVY_DARK = "#0F1E32"
BEIGE = "#D8C5A5"
CREAM = "#F5F1E8"
WHITE = "#FFFFFF"
GOLD = "#B99A68"
TEAL = "#5B9B91"
MUTED = "#5A6B7C"

CLASS_COLORS = {
    "Normal": "#4E9A79",
    "Inner_Race": "#C98A4B",
    "Ball": "#4A7FB5",
    "Outer_Race": "#B85D5D",
}

CLASS_DESCRIPTIONS = {
    "Normal": "Healthy bearing with smooth baseline vibration and no localized defect.",
    "Inner_Race": "Localized spall on the rotating inner raceway producing periodic high-frequency impacts.",
    "Ball": "Rolling element surface defect generating modulated impacts at ball spin frequency.",
    "Outer_Race": "Stationary outer raceway defect producing consistent load-zone impact harmonics.",
}

CLASS_LABELS = {
    "Normal": "Normal",
    "Inner_Race": "Inner Race",
    "Ball": "Ball",
    "Outer_Race": "Outer Race",
}


def apply_custom_styles() -> None:
    """Apply the Navy Blue, Warm Beige, and Cream presentation theme."""
    st.markdown(
        f"""
        <style>
        :root {{
            --ns-navy: {NAVY};
            --ns-beige: {BEIGE};
            --ns-cream: {CREAM};
            --ns-white: {WHITE};
            --ns-gold: {GOLD};
            --ns-teal: {TEAL};
        }}
        [data-testid="stAppViewContainer"] {{
            background: {CREAM};
            color: {NAVY};
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {NAVY} 0%, {NAVY_DARK} 100%);
            border-right: 2px solid {GOLD};
        }}
        [data-testid="stSidebar"] * {{
            color: {CREAM} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label {{
            font-weight: 600;
            padding: 0.45rem 0.6rem;
            border-radius: 8px;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: {GOLD};
            opacity: 0.45;
        }}
        .main .block-container {{
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}
        h1, h2, h3, h4 {{
            color: {NAVY};
            font-family: "Segoe UI", "Helvetica Neue", sans-serif;
        }}
        .ns-hero {{
            background: linear-gradient(125deg, {NAVY} 0%, #224169 62%, #2E587F 100%);
            color: {CREAM};
            padding: 1.5rem 1.9rem;
            border-radius: 16px;
            border-left: 6px solid {GOLD};
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 26px rgba(23, 43, 70, 0.18);
        }}
        .ns-hero h1 {{
            margin: 0 0 0.4rem 0;
            font-size: 1.95rem;
            font-weight: 700;
            color: {WHITE};
        }}
        .ns-hero p {{
            margin: 0;
            font-size: 0.98rem;
            color: {BEIGE};
            line-height: 1.45;
        }}
        .ns-eyebrow {{
            display: inline-block;
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            font-weight: 700;
            color: {GOLD};
            margin-bottom: 0.45rem;
        }}
        .ns-card {{
            background: {WHITE};
            border: 1px solid {BEIGE};
            border-radius: 13px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 3px 12px rgba(23, 43, 70, 0.06);
        }}
        .ns-card h4 {{
            margin: 0 0 0.35rem 0;
            color: {NAVY};
            font-size: 1rem;
        }}
        .ns-card p {{
            margin: 0;
            color: {MUTED};
            font-size: 0.9rem;
            line-height: 1.48;
        }}
        .ns-badge {{
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.8rem;
            color: {WHITE};
            letter-spacing: 0.02em;
        }}
        .ns-status {{
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.84rem;
            border: 1px solid;
        }}
        .ns-status-ready {{
            background: #E6F4EC;
            color: #256B4E;
            border-color: #A9D8BF;
        }}
        .ns-status-info {{
            background: #EBF3F8;
            color: {NAVY};
            border-color: #B9D2E2;
        }}
        .ns-status-warn {{
            background: #FAF1E1;
            color: #8A5B1E;
            border-color: {BEIGE};
        }}
        .ns-status-error {{
            background: #FBECEC;
            color: #9B3B3B;
            border-color: #E5B3B3;
        }}
        .ns-caption {{
            color: {MUTED};
            font-size: 0.87rem;
        }}
        [data-testid="stMetric"] {{
            background: {WHITE};
            border: 1px solid {BEIGE};
            border-radius: 11px;
            padding: 0.65rem 0.85rem;
            box-shadow: 0 2px 8px rgba(23, 43, 70, 0.05);
        }}
        [data-testid="stMetricLabel"] {{
            color: {MUTED};
            font-size: 0.78rem;
        }}
        [data-testid="stMetricValue"] {{
            color: {NAVY};
            font-weight: 700;
        }}
        .stButton > button {{
            background: {NAVY};
            color: {CREAM};
            border: 1px solid {NAVY};
            border-radius: 9px;
            font-weight: 700;
            padding: 0.5rem 1.1rem;
            box-shadow: 0 3px 10px rgba(23, 43, 70, 0.16);
        }}
        .stButton > button:hover {{
            background: {TEAL};
            border-color: {TEAL};
            color: {WHITE};
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {NAVY} 0%, {TEAL} 100%);
            border: 1px solid {GOLD};
            color: {WHITE};
            font-size: 1.02rem;
            padding: 0.65rem 1.3rem;
        }}
        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, {TEAL} 0%, {NAVY} 100%);
            color: {WHITE};
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.6rem;
            background: {CREAM};
        }}
        .stTabs [data-baseweb="tab"] {{
            background: {WHITE};
            color: {NAVY};
            border: 1px solid {BEIGE};
            border-radius: 9px;
            font-weight: 600;
            padding: 0.5rem 1.1rem;
        }}
        .stTabs [aria-selected="true"] {{
            background: {NAVY} !important;
            color: {CREAM} !important;
            border-color: {GOLD} !important;
        }}
        [data-testid="stExpander"] {{
            background: {WHITE};
            border: 1px solid {BEIGE};
            border-radius: 10px;
        }}
        [data-testid="stAlert"] {{
            border-radius: 9px;
        }}
        hr {{
            border-color: {BEIGE};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, eyebrow: str = "NEUROSENSE · BEARING HEALTH MONITORING") -> None:
    """Render a consistent Navy + Gold hero banner."""
    st.markdown(
        f"""
        <div class="ns-hero">
            <span class="ns-eyebrow">{eyebrow}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str, description: str = "") -> None:
    """Render a Navy section heading with an optional muted description."""
    st.markdown(f"### {title}")
    if description:
        st.markdown(f'<div class="ns-caption">{description}</div>', unsafe_allow_html=True)


def render_status(label: str, status: str = "ready") -> None:
    """Render a colored status pill: ready | info | warn | error."""
    st.markdown(
        f'<span class="ns-status ns-status-{status}">{label}</span>',
        unsafe_allow_html=True,
    )


def class_badge(class_name: str) -> str:
    """HTML span for a bearing class label using the shared class color."""
    color = CLASS_COLORS.get(class_name, NAVY)
    label = CLASS_LABELS.get(class_name, class_name)
    return f'<span class="ns-badge" style="background:{color};">{label}</span>'


def configure_chart_axes(ax, title: str, xlabel: str, ylabel: str, source: str, fs: int | None = None) -> None:
    """Apply consistent scientific styling to a Matplotlib axis."""
    ax.set_facecolor(WHITE)
    ax.set_title(title, color=NAVY, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=NAVY, fontsize=9)
    ax.set_ylabel(ylabel, color=NAVY, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BEIGE)
    ax.grid(True, alpha=0.25, color=GOLD, linewidth=0.7)
    subtitle = source if fs is None else f"{source} · fs = {fs:,} Hz"
    ax.text(
        0.0, -0.18, subtitle,
        transform=ax.transAxes,
        color=MUTED, fontsize=7.5, ha="left", va="top",
    )


def new_chart_figure(figsize: tuple[float, float] = (7.2, 3.4)):
    """Create a figure with the Cream background used across the app."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(WHITE)
    return fig, ax


def render_figure(fig) -> None:
    """Display a Matplotlib figure and release its resources."""
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
