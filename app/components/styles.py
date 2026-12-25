"""Navy Blue + Warm Beige visual identity and shared chart styling for NeuroSense."""

import matplotlib.pyplot as plt
import streamlit as st

NAVY = "#1B2437"
NAVY_DARK = "#1B2437"
BEIGE = "#9B87E0"
CREAM = "#F8F8F5"
WHITE = "#FFFFFF"
GOLD = "#9B87E0"
TEAL = "#7257D6"
MUTED = "#5B667A"

CLASS_COLORS = {
    "Normal": "#4E9A79",
    "Inner_Race": "#F59E0B",
    "Ball": "#2563EB",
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
    """NeuroSense light theme with top navigation."""
    st.markdown("""<style>
:root{color-scheme:light;--ink:#0B1437;--blue:#1740E8;--violet:#6A1BD9;--teal:#00796B}
[data-testid="stAppViewContainer"]{background:#F7F9FF;color:var(--ink)}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stHeader"]{display:none}
.block-container{max-width:1240px;padding:1rem 2rem 3rem}
h1,h2,h3{color:var(--ink);font-family:"Segoe UI",system-ui,sans-serif;letter-spacing:-.02em}
.st-key-topnav{background:#FFF;border-bottom:3px solid var(--blue);border-radius:12px;padding:.6rem 1rem;box-shadow:0 6px 20px #1740E81A;margin-bottom:1.2rem}
.st-key-topnav button{border:0;background:transparent;color:var(--ink);font-weight:600;padding:.3rem .2rem;white-space:nowrap}
.st-key-topnav button[kind="primary"]{background:var(--blue);color:#FFF}
.brand{font:800 1.3rem "Segoe UI",sans-serif;color:var(--blue)}
.stButton button,.stDownloadButton button{border-radius:8px;font-weight:700;transition:transform .15s,box-shadow .15s}
.stButton button:hover{transform:translateY(-1px);box-shadow:0 6px 14px #1740E833}
.hero{background:linear-gradient(135deg,#1740E8,#6A1BD9);border-radius:18px;padding:2.6rem 2.2rem;min-height:360px;margin-bottom:.6rem}
.hero h1{color:#FFF;font-size:2.7rem;line-height:1.1;padding:0}.hero p{color:#FFF;font-size:1.08rem}
.flow{display:flex;flex-wrap:wrap;gap:4px;margin:.5rem 0 1.5rem}
.flow div{flex:1 1 180px;background:var(--blue);color:#FFF;padding:1rem 1.4rem;font-weight:700;clip-path:polygon(0 0,93% 0,100% 50%,93% 100%,0 100%)}
.flow div:nth-child(2){background:#4330E0}.flow div:nth-child(3){background:var(--violet)}.flow div:nth-child(4){background:var(--teal)}
.band{border-radius:14px;padding:1.4rem 1.8rem;color:#FFF;margin-bottom:1rem}.band b{font-size:2rem;display:block}
[data-testid="stFileUploaderDropzone"]{background:#FFF;border:2px dashed var(--blue);border-radius:16px;padding:2.4rem}
[data-testid="stMetric"]{border-left:4px solid var(--blue);padding:.2rem .8rem}
.foot{border-top:1px solid #D5DBF0;margin-top:2.5rem;padding-top:.8rem;color:#465073;font-size:.85rem}
.ns-hero h1{font-size:1.8rem}.ns-eyebrow{display:none}
.ns-status{display:inline-block;padding:.3rem .8rem;border-radius:99px;border:1px solid;font-weight:700}
</style>""", unsafe_allow_html=True)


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
