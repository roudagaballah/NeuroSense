"""Four-page PDF built from the current session."""
import json
from datetime import datetime
from pathlib import Path
from io import BytesIO
import numpy as np
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table
from app.components.ns_maintenance import DISCLAIMER, advice

def _plot(x, y, xlabel, ylabel):
    fig = Figure(figsize=(7, 2.6)); ax = fig.subplots()
    ax.plot(x, y, lw=.6, color="#6D3FE0"); ax.set(xlabel=xlabel, ylabel=ylabel); fig.tight_layout()
    buf = BytesIO(); fig.savefig(buf, format="png", dpi=160); buf.seek(0)
    return Image(buf, width=480, height=178)

def build_report(state: dict, r: dict) -> bytes:
    s = getSampleStyleSheet(); sig = np.asarray(state["signal"], float); fs = state["sampling_rate"]
    a = advice(r); out = BytesIO()
    ev = json.loads((Path(__file__).resolve().parents[2] / "results/corrected/holdout/final_holdout_metrics.json").read_text())["recording_level"]
    H = lambda t: Paragraph(t, s["Heading1"])
    P = lambda t: Paragraph(str(t).replace("&", "&amp;").replace("<", "&lt;"), s["BodyText"])
    T = lambda rows: Table(rows, style=[("GRID", (0, 0), (-1, -1), .4, colors.grey)], hAlign="LEFT")
    cls = r["predicted_class"].replace("_", " ")
    spec = np.abs(np.fft.rfft(sig - sig.mean())) * 2 / sig.size
    story = [H("NeuroSense diagnostic report"), T([["Generated", datetime.now().strftime("%Y-%m-%d %H:%M")], ["Input", state["label"]], ["Status", "Healthy" if cls == "Normal" else "Fault predicted"], ["Predicted class", cls], ["Model", r["model_name"].upper()]]), PageBreak(),
        H("Signal analysis"), T([["Sampling rate", f"{fs} Hz"], ["Channel", state["channel"]], ["Samples", sig.size], *[[k, f"{v:.4g}"] for k, v in state["stats"].items() if k != "num_samples"]]),
        _plot(np.arange(sig.size) / fs, sig, "Time (s)", "Amplitude"), _plot(np.fft.rfftfreq(sig.size, 1 / fs), spec, "Frequency (Hz)", "Magnitude"), PageBreak(),
        H("AI diagnostic results"), T([["Class", "Mean softmax score"], *[[k, f"{v:.3f}"] for k, v in r["class_probabilities"].items()]]),
        P(a["why"]), P(f"Window agreement: {r['window_agreement']:.1%} over {r['num_windows']} windows."), P("Softmax scores are uncalibrated and are not accuracy or guaranteed confidence. The model was evaluated on a small CWRU holdout."), PageBreak(),
        H("Maintenance recommendations"), P(f"Priority: {a['priority']}"), *[P("Inspect: " + x) for x in a["inspect"]], *[P("Prevent: " + x) for x in a["prevent"]], P("Next step: record inspection findings before any replacement decision."), P(DISCLAIMER), PageBreak(), H("Project and evaluation information"), P("NeuroSense classifies CWRU-style bearing vibration signals."), P(f"GRU final holdout ({ev['num_recordings']} recordings, four classes): accuracy {ev['accuracy']:.2%}, macro-F1 {ev['macro_f1']:.2%}, balanced accuracy {ev['balanced_accuracy']:.2%}. These describe the evaluation set, not this prediction.")]
    num = lambda c, d: c.drawRightString(540, 30, f"NeuroSense | page {d.page}")
    SimpleDocTemplate(out, title="NeuroSense report").build(story, onFirstPage=num, onLaterPages=num)
    return out.getvalue()
