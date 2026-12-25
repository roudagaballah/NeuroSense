"""The seven pages. Inference and upload logic are reused from the existing app."""
import json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app.components import diagnosis_view as dv, signal_state as ss
from app.components.about_view import render_about_page
from app.components.dataset_view import render_dataset_explorer_page
from app.components.ns_bearing import bearing
from app.components.ns_maintenance import DISCLAIMER, advice, is_uncertain
from app.components.ns_report import build_report
from src.inference import predict_cwru_recording, predict_signal

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
RES = ROOT / "results"

def _go(label, page, **kw):
    st.button(label, on_click=ss.request_page, args=(page,), **kw)

def _need(value, message, page):
    if value is None:
        st.info(message); _go("Open " + page, page)
    return value is not None

def home():
    a, b = st.columns([5, 6], vertical_alignment="center")
    with a:
        st.markdown('<div class="hero"><h1>Hear bearing faults in the vibration.</h1><p>NeuroSense uses a trained GRU network to sort a vibration signal into normal, inner race, outer race or ball fault.</p></div>', unsafe_allow_html=True)
        x, y = st.columns(2)
        with x: _go("Start diagnosis", "Upload signal", type="primary", width="stretch")
        with y: _go("Explore performance", "Performance", width="stretch")
    with b:
        bearing(height=390, pick=True)
    st.subheader("How it works")
    st.markdown('<div class="flow"><div>Signal input</div><div>Signal processing</div><div>Deep learning</div><div>Fault diagnosis</div></div>', unsafe_allow_html=True)
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.subheader("About")
        render_about_page()
    with b:
        st.subheader("Capabilities")
        st.markdown("- MAT, NPY and CSV input\n- Waveform and frequency analysis\n- Maintenance guidance\n- PDF diagnostic report")

def upload():
    st.title("Upload signal")
    ck = ss.load_checkpoint_info_cached()
    if not ck["available"]:
        st.error(ck["error"]); return
    t1, t2, t3 = st.tabs(["Upload a file", "CWRU recording", "Dataset explorer"])
    with t1: dv._render_upload_tab(ck["meta"])
    with t2: dv._render_cwru_tab(ck["meta"])
    with t3: render_dataset_explorer_page()
    state = ss.get_active_signal()
    if state is None: return
    st.success(f"Ready: {state['label']}")
    if st.button("Run diagnosis", type="primary", key="ns_run_diagnosis"):
        try:
            with st.spinner("Running the trained model"):
                if state["source"] == "cwru":
                    r = predict_cwru_recording(int(state["recording_id"]), checkpoint_path=ck["path"], channel=state["channel"])
                else:
                    r = predict_signal(state["signal"], int(state["sampling_rate"]), ck["path"])
            ss.set_diagnosis_result(r); ss.request_page("Diagnosis"); st.rerun()
        except (ValueError, KeyError, OSError, RuntimeError) as e:
            st.error(f"Diagnosis failed: {e}")

def _line(df, x, y, color):
    st.altair_chart(alt.Chart(df).mark_line(strokeWidth=1, color=color).encode(x=alt.X(x, type="quantitative"), y=alt.Y(y, type="quantitative")).interactive(), width="stretch")

def signal():
    st.title("Signal visualization")
    state = ss.get_active_signal()
    if not _need(state, "Load a signal first.", "Upload signal"): return
    x, fs, q = np.asarray(state["signal"], float), state["sampling_rate"], state["stats"]
    st.caption(f"{state['label']}, channel {state['channel']}, {fs:,} Hz (amplitude units as recorded in the file)")
    for c, (n, k) in zip(st.columns(5), [("Duration (s)", "duration_seconds"), ("RMS", "rms"), ("Peak", "peak"), ("Kurtosis", "kurtosis"), ("Crest factor", "crest_factor")]):
        c.metric(n, f"{q[k]:.3f}")
    n = min(x.size, 4096)
    st.subheader("Raw waveform (first samples)")
    _line(pd.DataFrame({"Time (s)": np.arange(n) / fs, "Amplitude": x[:n]}), "Time (s)", "Amplitude", "#1740E8")
    a, b = st.columns(2)
    with a:
        st.subheader("Frequency spectrum")
        m = x[:65536]
        _line(pd.DataFrame({"Frequency (Hz)": np.fft.rfftfreq(m.size, 1 / fs), "Magnitude": np.abs(np.fft.rfft(m - m.mean())) * 2 / m.size}), "Frequency (Hz)", "Magnitude", "#6A1BD9")
    with b:
        st.subheader("Model input")
        r = ss.get_diagnosis_result()
        if r is None:
            st.info("The processed signal appears after you run a diagnosis.")
        else:
            y = r["resampled_signal"][:2048]
            _line(pd.DataFrame({"Time (s)": np.arange(y.size) / r["target_sampling_rate"], "Normalized": y}), "Time (s)", "Normalized", "#00796B")

def diagnosis():
    r = ss.get_diagnosis_result()
    if not _need(r, "No diagnosis for the current signal yet.", "Upload signal"): return
    cls = r["predicted_class"]; a = advice(r); ok = cls == "Normal"
    st.markdown(f'<div class="band" style="background:{"#00796B" if ok else "#C3143B"}">{"Healthy" if ok else "Fault predicted"}<b>{cls.replace("_", " ")}</b>Model: {r["model_name"].upper()}</div>', unsafe_allow_html=True)
    if is_uncertain(r): st.warning("Uncertain result. Verify with further inspection.")
    left, right = st.columns([6, 5], gap="large")
    with left: bearing(cls, 380)
    with right:
        st.subheader("Class scores")
        for k, v in r["class_probabilities"].items():
            st.progress(min(v, 1.0), text=f"{k.replace('_', ' ')}: {v:.3f}")
        st.caption("Uncalibrated softmax scores, not accuracy or guaranteed confidence.")
    st.subheader(f"Maintenance actions, priority: {a['priority']}")
    t1, t2 = st.tabs(["Inspect", "Prevent"])
    t1.markdown("".join(f"\n- {x}" for x in a["inspect"]))
    t2.markdown("".join(f"\n- {x}" for x in a["prevent"]))
    st.caption(f"{a['why']} {DISCLAIMER}")
    if st.toggle("Show technical detail"):
        dv._render_result(r, ss.load_checkpoint_info_cached()["path"])

def comparison():
    st.title("Model comparison")
    df = pd.read_csv(RES / "comparisons" / "model_comparison_selection_cv.csv")
    st.info("GRU was selected: highest cross-validation recording Macro-F1 among the six models. These are selection results, not holdout results.")
    cols = {"cv_rec_macro_f1_mean": "CV Macro-F1", "cv_rec_macro_f1_std": "Std", "cv_rec_balanced_accuracy": "Balanced acc.", "cv_detection_balanced_accuracy": "Healthy/fault", "training_time_s": "Train s", "parameters": "Parameters"}
    t = df.set_index("model")[list(cols)].rename(columns=cols)
    st.dataframe(t, use_container_width=True)
    st.bar_chart(t[["CV Macro-F1", "Balanced acc."]], stack=False, color=["#1740E8", "#6A1BD9"], horizontal=True)
    st.caption("Cross-validation precision and recall are not stored in this comparison file.")

def performance():
    st.title("Performance and evaluation")
    d = json.loads((RES / "corrected" / "holdout" / "final_holdout_metrics.json").read_text())
    r, det = d["recording_level"], d["recording_level_detection"]
    st.warning("The final holdout has only 13 recordings (one Normal), so these estimates are very uncertain.")
    t1, t2, t3 = st.tabs(["Four-class holdout", "Healthy vs fault", "Training and cross-validation"])
    with t1:
        for c, (n, k) in zip(st.columns(5), [("Accuracy", "accuracy"), ("Precision", "macro_precision"), ("Recall", "macro_recall"), ("Macro-F1", "macro_f1"), ("Balanced acc.", "balanced_accuracy")]):
            c.metric(n, f"{r[k]:.2%}")
        ci = r["bootstrap"]["macro_f1"]
        st.caption(f"Macro-F1 95% bootstrap interval: {ci['ci_lower']:.0%} to {ci['ci_upper']:.0%}.")
        names = list(r["per_class"])
        cm = pd.DataFrame([{"True": names[i], "Predicted": names[j], "n": v} for i, row in enumerate(r["confusion_matrix"]) for j, v in enumerate(row)])
        a, b = st.columns(2)
        base = alt.Chart(cm, height=300).encode(x=alt.X("Predicted:N", axis=alt.Axis(labelAngle=0)), y="True:N")
        a.altair_chart(base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(range=["#EEF1FF", "#1740E8"]), legend=None)) + base.mark_text(fontSize=18).encode(text="n:Q", color=alt.condition("datum.n > 2", alt.value("white"), alt.value("#0B1437"))), width="stretch")
        b.dataframe(pd.DataFrame(r["per_class"]).T, width="stretch")
    with t2:
        st.caption("A separate binary task. These are not four-class results.")
        for c, k in zip(st.columns(4), ["accuracy", "balanced_accuracy", "fault_recall", "normal_recall"]):
            c.metric(k.replace("_", " ").capitalize(), f"{det[k]:.0%}")
        st.caption(f"Based on {det['num_normal']} normal and {det['num_fault']} fault recordings.")
    with t3:
        st.caption("Cross-validation figures are selection-stage results, separate from the holdout.")
        for f in sorted((RES / "figures").glob("*.png")):
            if "training_curves" in f.name or "gru_cv" in f.name: st.image(str(f), caption=f.stem.replace("_", " "))

def reports():
    st.title("Diagnostic reports")
    state, r = ss.get_active_signal(), ss.get_diagnosis_result()
    if not _need(r, "Run a diagnosis to create a report.", "Upload signal"): return
    try:
        pdf = build_report(state, r)
    except Exception as e:
        st.error(f"Report generation failed: {e}"); return
    st.download_button("Download PDF report", pdf, "NeuroSense_report.pdf", "application/pdf", type="primary")
