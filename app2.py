import io
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import butter, find_peaks, savgol_filter, sosfiltfilt, welch

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="PulseSense | PPG Analysis",
    page_icon="💓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# THEME
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
    --teal: #20b2b5; --teal-dark: #087e91; --navy: #31577d;
    --muted: #7188a3; --border: #d9e8ef; --background: #f5f9fb;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--background) !important; color: var(--navy) !important; }
[data-testid="stHeader"] { background: #ffffff !important; height: 3.5rem !important; z-index: 999 !important; }
.main .block-container {
    max-width: 1600px; width: 100%;
    padding-top: 4.5rem !important; padding-bottom: 2.5rem !important;
    padding-left: clamp(1rem, 3vw, 3rem) !important; padding-right: clamp(1rem, 3vw, 3rem) !important;
}
.stApp p, .stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"] { color: var(--navy); }
h1, h2, h3, h4, h5 { color: var(--navy) !important; line-height: 1.35 !important; overflow-wrap: anywhere; }
[data-testid="stSidebar"] { background: #ffffff !important; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] * { color: var(--navy); }
[data-testid="stSidebar"] h3 { font-size: 15px; letter-spacing: 1px; margin-top: 0.4rem; }
[data-testid="stSidebar"] input { color: var(--navy) !important; background: #ffffff !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #ffffff !important; color: var(--navy) !important; }
.brand { font-size: clamp(20px, 2vw, 27px); font-weight: 800; letter-spacing: 2px; color: var(--navy) !important; padding: 0 0 14px; }
.brand span { color: var(--teal) !important; }
.hero {
    background: linear-gradient(115deg, #20b2b5, #39b9ba); color: #ffffff !important;
    border-radius: 8px; padding: clamp(22px, 3vw, 40px); margin: 10px 0 25px; overflow-wrap: anywhere;
}
.hero h1 { color: #ffffff !important; font-size: clamp(25px, 3vw, 46px); line-height: 1.15 !important; font-weight: 800; margin: 0 0 12px; }
.hero h3 { color: #ffffff !important; font-size: clamp(12px, 1.2vw, 16px); letter-spacing: 1px; margin: 0 0 12px; }
.hero p { color: #ffffff !important; font-size: 14px; line-height: 1.7; max-width: 720px; margin-bottom: 0; }
.section-title { font-size: 17px; letter-spacing: 2px; font-weight: 800; color: var(--navy) !important; margin: 15px 0 6px; }
.section-line { height: 3px; width: 55px; background: var(--teal); margin-bottom: 18px; }
.panel, .metric-card {
    background: #ffffff; border: 1px solid var(--border); border-radius: 10px;
    padding: 18px; margin-bottom: 15px; min-width: 0;
}
.panel-title { color: var(--navy) !important; font-weight: 800; font-size: 14px; letter-spacing: 1.2px; margin-bottom: 12px; }
.metric-label { font-size: 12px; color: var(--muted) !important; font-weight: 600; }
.metric-value { font-size: clamp(21px, 2vw, 27px); font-weight: 800; color: var(--navy) !important; margin: 7px 0; overflow-wrap: anywhere; }
.metric-note, .small-note { color: var(--muted) !important; font-size: 12px; line-height: 1.7; }
.check-row { display: flex; gap: 10px; padding: 8px 0; border-bottom: 1px solid #e4edf3; font-size: 13px; }
.stButton > button { background: var(--teal) !important; color: #ffffff !important; border: none; border-radius: 25px; font-weight: 700; min-height: 42px; }
.stButton > button:hover { background: var(--teal-dark) !important; }
[data-testid="stDownloadButton"] button { background: #ffffff !important; border: 1px solid var(--teal) !important; color: var(--teal-dark) !important; border-radius: 8px; }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 8px; }
.stTabs [data-baseweb="tab"] { color: var(--navy) !important; font-weight: 600; }
[data-testid="stPlotlyChart"], [data-testid="stHorizontalBlock"], [data-testid="column"] { min-width: 0 !important; }
@media (max-width: 768px) {
    .main .block-container { padding-top: 4rem !important; padding-left: 0.8rem !important; padding-right: 0.8rem !important; }
    .hero { padding: 22px 18px; }
}
</style>
""", unsafe_allow_html=True)

TEAL = "#20b2b5"
DARK = "#31577d"
MUTED = "#7188a3"
GRID = "#e4edf3"
STATE_COLORS = {
    "Near baseline": "#3aa88f",
    "Mild change": "#e0a34c",
    "Elevated arousal": "#d9534f",
    "Low quality / insufficient": "#b0bcc8",
    "No baseline": "#b0bcc8",
}
TIME_NAMES = {"time", "time [s]", "time (s)", "time_s", "t", "timestamp", "seconds", "sec"}
PREFERRED_SIGNALS = ["PLETH", "PPG", "PPG_SIGNAL", "PLETHYSMOGRAPH", "PLETHYSMOGRAPHY"]

# Keys of sidebar widgets that "Reset" restores to default.
SETTING_KEYS = [
    "fs_manual", "use_time_fs", "filt", "band", "sgms", "refine", "min_hr",
    "max_hr", "prom", "rej_on", "rej_pct", "win_s", "base_n", "min_q",
    "hr_up", "rm_down", "haar", "show_raw", "show_haar", "show_peaks",
]


def reset_settings():
    for key in SETTING_KEYS:
        st.session_state.pop(key, None)


# ============================================================
# DATA HELPERS
# ============================================================
@st.cache_data(show_spinner=False)
def load_csv(raw: bytes):
    return pd.read_csv(io.BytesIO(raw))


@st.cache_data(show_spinner=False)
def make_demo(fs=125, duration=240, seed=7):
    """Synthetic PPG: calm first half, raised HR and reduced variability in second half."""
    rng = np.random.default_rng(seed)
    beats = [0.5]
    while beats[-1] < duration:
        t = beats[-1]
        ramp = 0.0 if t < duration / 2 else min((t - duration / 2) / 30.0, 1.0)
        hr = 66 + 24 * ramp
        sigma = 0.045 - 0.030 * ramp
        beats.append(t + 60.0 / hr + rng.normal(0, sigma))
    n = int(fs * duration)
    t = np.arange(n) / fs
    sig = np.zeros(n)
    for tb in beats:
        lo, hi = int(max(0, (tb - 0.5) * fs)), int(min(n, (tb + 1.0) * fs))
        tt = t[lo:hi]
        sig[lo:hi] += (np.exp(-((tt - tb - 0.12) / 0.06) ** 2)
                       + 0.35 * np.exp(-((tt - tb - 0.38) / 0.09) ** 2))
    sig += 0.25 * np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.03, n)
    return pd.DataFrame({
        "Time [s]": t,
        "PLETH": sig,
        "phase": np.where(t < duration / 2, "baseline", "stress"),
    })


def find_time_column(df):
    for col in df.columns:
        if col.strip().lower() in TIME_NAMES:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().mean() > 0.9 and s.dropna().is_monotonic_increasing:
                return col
    return None


def estimate_fs(df, time_col):
    if time_col is None:
        return None
    t = pd.to_numeric(df[time_col], errors="coerce").dropna().to_numpy()
    if len(t) < 3:
        return None
    dt = np.median(np.diff(t))
    return round(float(1.0 / dt), 3) if dt > 0 else None


def safe_float(value, digits=3):
    try:
        value = float(value)
        return f"{value:.{digits}f}" if np.isfinite(value) else "N/A"
    except (TypeError, ValueError):
        return "N/A"


def fmt(value, digits=1, unit=""):
    text = safe_float(value, digits)
    return "N/A" if text == "N/A" else f"{text}{unit}"


def csv_bytes(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8")


# ============================================================
# SIGNAL PROCESSING
# ============================================================
def apply_filter(x, fs, mode, lo, hi, sg_ms):
    """Returns (filtered_signal, note)."""
    if mode == "None":
        return x.copy(), "No filtering applied."
    if mode.startswith("Band-pass"):
        nyq = fs / 2.0
        hi_eff = min(hi, 0.95 * nyq)
        if lo < hi_eff:
            try:
                sos = butter(3, [lo, hi_eff], btype="band", fs=fs, output="sos")
                return sosfiltfilt(sos, x), f"Zero-phase Butterworth band-pass {lo:.1f}–{hi_eff:.1f} Hz."
            except ValueError:
                pass
        mode = "Smoothing (Savitzky–Golay)"
        note_prefix = "Band-pass not possible for this sampling rate/length; used smoothing instead. "
    else:
        note_prefix = ""
    window = max(5, int(round(fs * sg_ms / 1000.0)))
    if window % 2 == 0:
        window += 1
    largest_odd = len(x) if len(x) % 2 == 1 else len(x) - 1
    window = min(window, largest_odd)
    if window < 5:
        return x.copy(), note_prefix + "Signal too short to smooth."
    out = savgol_filter(x, window_length=window, polyorder=min(3, window - 2))
    return out, note_prefix + f"Savitzky–Golay smoothing, window {window} samples."


def haar_approximation(signal, level=4):
    """NumPy-only Haar low-frequency approximation (not db4)."""
    x = np.asarray(signal, dtype=float)
    if len(x) < 2:
        return x.copy(), 0
    max_level = max(1, int(np.floor(np.log2(len(x)))))
    actual_level = min(max(1, int(level)), max_level)
    block = 2 ** actual_level
    pad = (-len(x)) % block
    padded = np.pad(x, (0, pad), mode="edge") if pad else x.copy()
    approx, done = padded.copy(), 0
    for _ in range(actual_level):
        if len(approx) < 2:
            break
        approx = (approx[0::2] + approx[1::2]) / np.sqrt(2.0)
        done += 1
    rec = approx.copy()
    for _ in range(done):
        rec = np.repeat(rec / np.sqrt(2.0), 2)
    return rec[:len(x)], done


def refine_peak_times(signal, peaks, fs, refine):
    """Parabolic interpolation gives sub-sample peak timing (matters at low fs)."""
    peaks = np.asarray(peaks, dtype=int)
    times = peaks.astype(float)
    if refine:
        for k, p in enumerate(peaks):
            if 1 <= p < len(signal) - 1:
                y0, y1, y2 = signal[p - 1], signal[p], signal[p + 1]
                denom = y0 - 2 * y1 + y2
                if denom != 0:
                    times[k] = p + float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return times / fs


def interval_validity(ibi, min_hr, max_hr, reject_on, reject_pct):
    """Physiological range check plus optional local-median outlier rejection."""
    valid = (ibi >= 60.0 / max_hr) & (ibi <= 60.0 / min_hr)
    if reject_on and len(ibi) >= 3:
        med = pd.Series(ibi).rolling(5, center=True, min_periods=2).median().to_numpy()
        valid &= np.abs(ibi - med) / med <= reject_pct / 100.0
    return valid


def hrv_metrics(ibi, valid):
    """Pulse-rate variability. Successive differences use ADJACENT valid intervals only."""
    nan = np.nan
    res = {"mean_hr": nan, "mean_ibi": nan, "sdnn": nan, "rmssd": nan,
           "pnn50": nan, "sd1": nan, "sd2": nan,
           "n_valid": int(valid.sum()), "n_total": int(len(ibi))}
    v = ibi[valid]
    if len(v) == 0:
        return res
    res["mean_ibi"] = float(v.mean())
    res["mean_hr"] = 60.0 / res["mean_ibi"]
    if len(v) >= 2:
        res["sdnn"] = float(np.std(v, ddof=1))
    if len(ibi) >= 2:
        adjacent = valid[:-1] & valid[1:]
        d = np.diff(ibi)[adjacent]
        if len(d) >= 1:
            res["rmssd"] = float(np.sqrt(np.mean(d ** 2)))
            res["pnn50"] = float(100.0 * np.mean(np.abs(d) > 0.05))
        if len(d) >= 2 and np.isfinite(res["sdnn"]):
            sdsd = float(np.std(d, ddof=1))
            res["sd1"] = sdsd / np.sqrt(2.0)
            val = 2 * res["sdnn"] ** 2 - 0.5 * sdsd ** 2
            res["sd2"] = float(np.sqrt(val)) if val > 0 else nan
    return res


def quality_assessment(signal, valid_intervals, total_intervals):
    """Exploratory heuristic, not a validated clinical SQI."""
    signal = np.asarray(signal, dtype=float)
    if len(signal) == 0:
        return 0, "Poor"
    nonflat = 0.0 if float(np.nanstd(signal)) < 1e-8 else 1.0
    ratio = valid_intervals / total_intervals if total_intervals > 0 else 0.0
    ratio = float(np.clip(ratio, 0, 1))
    pulse = min(valid_intervals / 3.0, 1.0)
    score = int(np.clip(round(60 * ratio + 20 * nonflat + 20 * pulse), 0, 100))
    label = "Good" if score >= 80 else "Review" if score >= 50 else "Poor"
    return score, label


def spectral_hr(signal, fs, min_hr, max_hr):
    """Independent HR estimate from the Welch spectrum, used to cross-check peak detection."""
    nperseg = int(min(len(signal), max(16, fs * 10)))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    band = (freqs >= min_hr / 60.0) & (freqs <= max_hr / 60.0)
    if not band.any() or not np.any(psd[band] > 0):
        return np.nan, freqs, psd
    return float(freqs[band][np.argmax(psd[band])] * 60.0), freqs, psd


def build_windows(signal, fs, ibi, ibi_t, valid, win_s, labels, offset):
    duration = len(signal) / fs
    rows = []
    for start in np.arange(0, duration, win_s):
        end = min(start + win_s, duration)
        if end - start < 0.5 * win_s:
            continue
        left, right = int(start * fs), min(int(end * fs), len(signal))
        seg = signal[left:right]
        if len(seg) < 5:
            continue
        sel = (ibi_t >= start) & (ibi_t < end)
        m = hrv_metrics(ibi[sel], valid[sel])
        q, ql = quality_assessment(seg, m["n_valid"], m["n_total"])
        row = {
            "Window Start (s)": round(float(offset + start), 2),
            "Window End (s)": round(float(offset + end), 2),
            "Mean HR (BPM)": m["mean_hr"],
            "Mean IBI (ms)": m["mean_ibi"] * 1000 if np.isfinite(m["mean_ibi"]) else np.nan,
            "SDNN (ms)": m["sdnn"] * 1000 if np.isfinite(m["sdnn"]) else np.nan,
            "RMSSD (ms)": m["rmssd"] * 1000 if np.isfinite(m["rmssd"]) else np.nan,
            "pNN50 (%)": m["pnn50"],
            "SD1 (ms)": m["sd1"] * 1000 if np.isfinite(m["sd1"]) else np.nan,
            "SD2 (ms)": m["sd2"] * 1000 if np.isfinite(m["sd2"]) else np.nan,
            "Signal SD": float(np.std(seg)),
            "Amplitude Range": float(np.ptp(seg)),
            "Valid Intervals": m["n_valid"],
            "Total Intervals": m["n_total"],
            "Quality Score": q,
            "Quality Label": ql,
        }
        if labels is not None:
            row["Label"] = str(pd.Series(labels[left:right]).mode().iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def add_baseline_comparison(win, base_n, min_q, hr_up, rm_down):
    """Compare each window with the user's baseline windows. Exploratory, not diagnostic."""
    w = win.copy()
    base = w.head(base_n)
    base = base[(base["Quality Score"] >= min_q) & base["Mean HR (BPM)"].notna()]
    if base.empty:
        w["ΔHR (%)"] = np.nan
        w["ΔRMSSD (%)"] = np.nan
        w["Relative State"] = "No baseline"
        return w, None
    b_hr = float(base["Mean HR (BPM)"].median())
    b_rm = float(base["RMSSD (ms)"].median()) if base["RMSSD (ms)"].notna().any() else np.nan
    w["ΔHR (%)"] = (w["Mean HR (BPM)"] - b_hr) / b_hr * 100.0
    w["ΔRMSSD (%)"] = ((w["RMSSD (ms)"] - b_rm) / b_rm * 100.0
                       if np.isfinite(b_rm) and b_rm > 0 else np.nan)

    def state(row):
        if row["Quality Score"] < min_q or not np.isfinite(row["Mean HR (BPM)"]):
            return "Low quality / insufficient"
        hr_flag = row["ΔHR (%)"] >= hr_up
        rm_flag = np.isfinite(row["ΔRMSSD (%)"]) and row["ΔRMSSD (%)"] <= -rm_down
        if hr_flag and rm_flag:
            return "Elevated arousal"
        if hr_flag or rm_flag:
            return "Mild change"
        return "Near baseline"

    w["Relative State"] = w.apply(state, axis=1)
    return w, {"hr": b_hr, "rmssd": b_rm, "n": len(base)}


def style_figure(fig, height=330):
    fig.update_layout(
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, sans-serif", color=DARK, size=11),
        margin=dict(l=45, r=20, t=50, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def kpi(col, label, value, note, foot):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div style="color:{TEAL};font-size:12px;font-weight:700;">{note}</div>
            <div class="metric-note">{foot}</div>
        </div>""", unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-line"></div>',
                unsafe_allow_html=True)


# ============================================================
# SIDEBAR  (every control below changes the analysis)
# ============================================================
st.markdown('<div class="brand">◉ PULSE<span>SENSE</span></div>', unsafe_allow_html=True)

df = None
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.caption("Every setting re-runs the full analysis.")

    st.markdown("### 1 · DATA")
    use_demo = st.checkbox("Use synthetic demo signal", value=False,
                           help="Calm first half, raised HR / lower variability in second half.")
    uploaded_file = None if use_demo else st.file_uploader("Upload PPG CSV", type=["csv"])

    if use_demo:
        df = make_demo()
    elif uploaded_file is not None:
        try:
            df = load_csv(uploaded_file.getvalue())
            df.columns = df.columns.astype(str).str.strip()
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            df = None

    if df is None or df.empty:
        df = None
        st.info("Upload a CSV (or tick the demo box) to unlock the remaining controls.")
    else:
        time_col = find_time_column(df)
        numeric_cols = [
            c for c in df.columns
            if c != time_col and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 5
        ]
        if not numeric_cols:
            st.error("No usable numeric signal column was found.")
            df = None

    if df is not None:
        default_col = next(
            (c for n in PREFERRED_SIGNALS for c in numeric_cols if c.upper() == n),
            numeric_cols[0],
        )
        signal_col = st.selectbox("PPG signal column", numeric_cols,
                                  index=numeric_cols.index(default_col),
                                  help="For BIDMC use PLETH. RESP is respiration, not PPG.")
        label_options = ["None"] + [
            c for c in df.columns
            if c not in (time_col, signal_col) and 2 <= df[c].nunique() <= 10
        ]
        label_col = st.selectbox("Label column (optional)", label_options,
                                 help="e.g. baseline/stress. Used for group comparison and ML-ready export.")

        fs_detected = estimate_fs(df, time_col)
        use_time_fs = False
        if fs_detected:
            use_time_fs = st.checkbox(f"Use sampling rate from time column ({fs_detected:g} Hz)",
                                      value=True, key="use_time_fs")
        fs = float(fs_detected) if use_time_fs else float(
            st.number_input("Sampling rate (Hz)", 1.0, 5000.0, 125.0, 1.0, key="fs_manual"))

        duration_full = len(df) / fs
        if duration_full >= 10:
            seg_range = st.slider("Analysis segment (s)", 0.0, float(duration_full),
                                  (0.0, float(duration_full)), step=1.0,
                                  help="Crop the recording, e.g. to exclude motion artifacts.")
        else:
            seg_range = (0.0, float(duration_full))

        st.markdown("### 2 · PREPROCESSING")
        filter_mode = st.selectbox(
            "Filter", ["Band-pass (Butterworth)", "Smoothing (Savitzky–Golay)", "None"], key="filt")
        band_lo, band_hi, sg_ms = 0.5, 8.0, 150
        if filter_mode.startswith("Band-pass"):
            band_lo, band_hi = st.slider("Pass band (Hz)", 0.1, 10.0, (0.5, 8.0), 0.1, key="band")
        elif filter_mode.startswith("Smoothing"):
            sg_ms = st.slider("Smoothing window (ms)", 40, 400, 150, 10, key="sgms")
        refine = st.checkbox("Sub-sample peak timing", value=True, key="refine",
                             help="Parabolic interpolation; reduces timing error at low sampling rates.")

        st.markdown("### 3 · PULSE DETECTION")
        min_hr = st.slider("Minimum plausible HR (BPM)", 30, 80, 40, key="min_hr")
        max_hr = st.slider("Maximum plausible HR (BPM)", 120, 220, 200, key="max_hr")
        prominence_factor = st.slider("Peak sensitivity", 0.05, 1.00, 0.25, 0.05, key="prom",
                                      help="Peak prominence as a fraction of signal SD. Lower = more peaks.")
        reject_on = st.checkbox("Reject outlier intervals", value=True, key="rej_on")
        reject_pct = st.slider("Max deviation from local median (%)", 10, 60, 30, 5,
                               key="rej_pct", disabled=not reject_on)

        st.markdown("### 4 · WINDOWS & BASELINE")
        window_seconds = st.slider("Window length (s)", 10, 300, 30, 10, key="win_s")
        baseline_n = st.slider("Baseline windows (from start)", 1, 10, 2, key="base_n",
                               help="First N windows define the personal baseline.")
        min_quality = st.slider("Min window quality score", 0, 100, 60, 5, key="min_q",
                                help="Windows below this are excluded from baseline and flagged.")
        hr_up = st.slider("HR rise threshold (%)", 3, 40, 10, key="hr_up")
        rm_down = st.slider("RMSSD drop threshold (%)", 5, 70, 20, 5, key="rm_down")

        st.markdown("### 5 · DISPLAY")
        haar_level = st.slider("Haar approximation level", 1, 6, 4, key="haar")
        show_raw = st.checkbox("Show raw signal", True, key="show_raw")
        show_haar = st.checkbox("Show Haar approximation", False, key="show_haar")
        show_peaks = st.checkbox("Show detected peaks", True, key="show_peaks")

        st.button("↺ Reset all settings", on_click=reset_settings)

# ============================================================
# LANDING PAGE (no data yet)
# ============================================================
if df is None:
    st.markdown("""
    <div class="hero">
        <h1>UNDERSTAND YOUR PULSE</h1>
        <h3>PPG QUALITY &nbsp;•&nbsp; PULSE-RATE VARIABILITY &nbsp;•&nbsp; BASELINE-RELATIVE AROUSAL</h3>
        <p>Upload a PPG recording in the sidebar. PulseSense filters the waveform, detects pulses,
        checks reliability, computes pulse-rate variability per window and compares each window with
        your own baseline. Use the demo signal to see it working immediately.</p>
    </div>""", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, title, body in [
        (c1, "1 · LOAD", "CSV with a PPG column (BIDMC: PLETH). Sampling rate is read from the time column when present."),
        (c2, "2 · TUNE", "Choose filter, plausible HR range, outlier rejection, window length and baseline windows."),
        (c3, "3 · INTERPRET", "Reliability checks, HRV, baseline-relative state per window and ML-ready CSV export."),
    ]:
        with col:
            st.markdown(f'<div class="panel"><div class="panel-title">{title}</div>{body}</div>',
                        unsafe_allow_html=True)
    st.stop()

# ============================================================
# PROCESSING PIPELINE
# ============================================================
try:
    raw_full = pd.to_numeric(df[signal_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    missing_count = int(raw_full.isna().sum())
    if raw_full.isna().all():
        st.error("The selected column has no valid numeric samples.")
        st.stop()
    raw_full = raw_full.interpolate(limit_direction="both").to_numpy(dtype=float)

    i0 = int(seg_range[0] * fs)
    i1 = min(int(seg_range[1] * fs), len(raw_full))
    raw_signal = raw_full[i0:i1]
    offset = i0 / fs

    if len(raw_signal) < max(10, int(fs * 5)):
        st.error("The analysis segment is too short. Use at least ~5 seconds.")
        st.stop()

    labels = None
    if label_col != "None":
        labels = df[label_col].iloc[i0:i1].astype(str).to_numpy()

    raw_signal = raw_signal - np.median(raw_signal)
    filtered_signal, filter_note = apply_filter(raw_signal, fs, filter_mode, band_lo, band_hi, sg_ms)
    haar_signal, haar_done = haar_approximation(filtered_signal, haar_level)

    peaks, _ = find_peaks(
        filtered_signal,
        distance=max(1, int(fs * 60.0 / max_hr)),
        prominence=max(float(np.std(filtered_signal)) * prominence_factor, 1e-8),
    )
    peaks = np.asarray(peaks, dtype=int)
    peak_times = refine_peak_times(filtered_signal, peaks, fs, refine)

    ibi = np.diff(peak_times)
    ibi_t = peak_times[:-1] + ibi / 2.0 if len(ibi) else np.array([])
    valid = interval_validity(ibi, min_hr, max_hr, reject_on, reject_pct) if len(ibi) else np.array([], dtype=bool)

    metrics = hrv_metrics(ibi, valid)
    q_score, q_label = quality_assessment(filtered_signal, metrics["n_valid"], metrics["n_total"])
    spec_hr, freqs, psd = spectral_hr(filtered_signal, fs, min_hr, max_hr)

    duration = len(filtered_signal) / fs
    time_axis = offset + np.arange(len(filtered_signal)) / fs

    windows = build_windows(filtered_signal, fs, ibi, ibi_t, valid, window_seconds, labels, offset)
    # build_windows works in segment-relative time; ibi_t is already segment-relative.
    base_info = None
    if not windows.empty:
        windows, base_info = add_baseline_comparison(windows, baseline_n, min_quality, hr_up, rm_down)

    # --------------------------------------------------------
    # Reliability checks
    # --------------------------------------------------------
    valid_ratio = metrics["n_valid"] / metrics["n_total"] if metrics["n_total"] else 0.0
    hr_gap = abs(metrics["mean_hr"] - spec_hr) if np.isfinite(metrics["mean_hr"]) and np.isfinite(spec_hr) else np.nan
    timing_res_ms = 1000.0 / fs
    checks = [
        (duration >= 120, f"Recording length {duration:.0f} s",
         "≥ 120 s recommended for stable variability estimates."),
        (valid_ratio >= 0.8, f"Valid pulse intervals {valid_ratio * 100:.0f}%",
         "≥ 80% of detected intervals should pass range/outlier checks."),
        (np.isfinite(hr_gap) and hr_gap <= 5,
         f"Peak HR vs spectral HR gap {fmt(hr_gap, 1, ' BPM')}",
         "A small gap means peak detection agrees with the dominant pulse frequency."),
        (fs >= 50, f"Sampling rate {fs:g} Hz",
         "≥ 50 Hz is advisable for beat-to-beat timing."),
        (timing_res_ms <= 8 or refine, f"Timing resolution {timing_res_ms:.1f} ms"
         + (" (sub-sample refinement on)" if refine else ""),
         "RMSSD/pNN50 are sensitive to timing resolution."),
        (missing_count == 0, f"Missing samples interpolated: {missing_count}",
         "Interpolated samples can distort pulse shape."),
    ]

    # ========================================================
    # HEADER
    # ========================================================
    src_name = "Synthetic demo" if use_demo else uploaded_file.name
    st.markdown(f"### {src_name}")
    st.markdown(
        f'<p class="small-note">Column: <b>{signal_col}</b> · {fs:g} Hz · segment '
        f'{offset:.0f}–{offset + duration:.0f} s · {filter_note}</p>',
        unsafe_allow_html=True)

    tab_over, tab_sig, tab_hrv, tab_win, tab_exp = st.tabs(
        ["Overview", "Signal", "Pulse & HRV", "Windows & Baseline", "Export"])

    # ========================================================
    # OVERVIEW
    # ========================================================
    with tab_over:
        c = st.columns(4)
        kpi(c[0], "SIGNAL QUALITY", f"{q_score}/100", q_label, "Heuristic score")
        kpi(c[1], "MEAN HEART RATE", fmt(metrics["mean_hr"], 1, " BPM"),
            "From valid intervals", "Estimate, not a diagnosis")
        kpi(c[2], "RMSSD", fmt(metrics["rmssd"] * 1000, 1, " ms"),
            "Pulse-rate variability", "Short recordings are unreliable")
        kpi(c[3], "VALID BEATS", f"{metrics['n_valid']}/{metrics['n_total']}",
            f"{len(peaks)} peaks detected", f"{valid_ratio * 100:.0f}% passed checks")
        c = st.columns(4)
        kpi(c[0], "SDNN", fmt(metrics["sdnn"] * 1000, 1, " ms"), "Overall variability", "Pulse-interval SD")
        kpi(c[1], "pNN50", fmt(metrics["pnn50"], 1, " %"), "Intervals differing >50 ms",
            "Sensitive to timing resolution")
        kpi(c[2], "SPECTRAL HR", fmt(spec_hr, 1, " BPM"), "Welch cross-check",
            f"Gap to peak HR: {fmt(hr_gap, 1, ' BPM')}")
        kpi(c[3], "DURATION", f"{duration:.1f} s", f"{len(filtered_signal):,} samples",
            f"{len(windows)} analysis windows")

        left, right = st.columns([1.4, 1])
        with left:
            rows_html = "".join(
                f'<div class="check-row"><span>{"✅" if ok else "⚠️"}</span>'
                f'<span><b>{title}</b><br><span class="small-note">{hint}</span></span></div>'
                for ok, title, hint in checks)
            st.markdown(f'<div class="panel"><div class="panel-title">RELIABILITY CHECKS</div>{rows_html}</div>',
                        unsafe_allow_html=True)
        with right:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=q_score,
                number={"suffix": "/100", "font": {"size": 32, "color": DARK}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": MUTED}, "bar": {"color": TEAL},
                    "bgcolor": "white", "borderwidth": 0,
                    "steps": [{"range": [0, 50], "color": "#f8e8e8"},
                              {"range": [50, 80], "color": "#fff3d7"},
                              {"range": [80, 100], "color": "#e4f6f5"}],
                    "threshold": {"line": {"color": DARK, "width": 3}, "thickness": 0.8, "value": 80},
                },
                title={"text": q_label}))
            gauge.update_layout(height=260, paper_bgcolor="white", margin=dict(l=15, r=15, t=40, b=15))
            st.markdown('<div class="panel"><div class="panel-title">SIGNAL QUALITY</div>', unsafe_allow_html=True)
            st.plotly_chart(gauge, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        if not windows.empty:
            counts = windows["Relative State"].value_counts()
            summary = " · ".join(f"{k}: {v}" for k, v in counts.items())
            st.markdown(f'<div class="panel"><div class="panel-title">BASELINE-RELATIVE SUMMARY</div>'
                        f'{summary}<br><span class="small-note">Exploratory comparison with your own baseline; '
                        f'not a stress diagnosis. See the Windows & Baseline tab.</span></div>',
                        unsafe_allow_html=True)

    # ========================================================
    # SIGNAL
    # ========================================================
    with tab_sig:
        view_len = min(30.0, duration)
        if duration > 10:
            view = st.slider("Waveform view (s)", float(offset), float(offset + duration),
                             (float(offset), float(offset + view_len)), step=1.0)
        else:
            view = (offset, offset + duration)
        in_view = (time_axis >= view[0]) & (time_axis <= view[1])

        fig = go.Figure()
        if show_raw:
            fig.add_trace(go.Scattergl(x=time_axis[in_view], y=raw_signal[in_view], mode="lines",
                                       name="Raw", line=dict(color="#8bcfd2", width=1)))
        fig.add_trace(go.Scattergl(x=time_axis[in_view], y=filtered_signal[in_view], mode="lines",
                                   name="Filtered", line=dict(color=TEAL, width=1.7)))
        if show_haar:
            fig.add_trace(go.Scattergl(x=time_axis[in_view], y=haar_signal[in_view], mode="lines",
                                       name=f"Haar approx (level {haar_done})",
                                       line=dict(color="#2ca02c", width=1.5, dash="dash")))
        if show_peaks and len(peaks):
            pt = offset + peak_times
            sel = (pt >= view[0]) & (pt <= view[1])
            fig.add_trace(go.Scattergl(x=pt[sel], y=filtered_signal[peaks][sel], mode="markers",
                                       name="Peaks", marker=dict(color="#087e91", size=7)))
        fig.update_layout(title="Pulse waveform and detected peaks", xaxis_title="Time (s)",
                          yaxis_title="Amplitude (relative units)")
        style_figure(fig, 380)
        st.plotly_chart(fig, width="stretch")

        fig_psd = go.Figure(go.Scatter(x=freqs * 60.0, y=psd, mode="lines", line=dict(color=TEAL, width=2)))
        fig_psd.add_vrect(x0=min_hr, x1=max_hr, fillcolor=TEAL, opacity=0.06, line_width=0)
        if np.isfinite(spec_hr):
            fig_psd.add_vline(x=spec_hr, line_dash="dash", line_color=DARK,
                              annotation_text=f"{spec_hr:.0f} BPM")
        fig_psd.update_layout(title="Power spectrum (shaded = plausible HR range)",
                              xaxis_title="Frequency (cycles per minute)", yaxis_title="Power",
                              xaxis=dict(range=[0, min(float(max_hr) * 1.5, fs * 30)]))
        style_figure(fig_psd, 300)
        st.plotly_chart(fig_psd, width="stretch")

    # ========================================================
    # PULSE & HRV
    # ========================================================
    with tab_hrv:
        a, b = st.columns([1.5, 1])
        with a:
            if len(ibi):
                fig_ibi = go.Figure()
                fig_ibi.add_trace(go.Scatter(x=offset + ibi_t[valid], y=ibi[valid] * 1000, mode="lines+markers",
                                             name="Valid IBI", line=dict(color=TEAL, width=2), marker=dict(size=5)))
                if (~valid).any():
                    fig_ibi.add_trace(go.Scatter(x=offset + ibi_t[~valid], y=ibi[~valid] * 1000, mode="markers",
                                                 name="Rejected", marker=dict(color="#d9534f", size=8, symbol="x")))
                fig_ibi.update_layout(title="Inter-beat intervals", xaxis_title="Time (s)", yaxis_title="Interval (ms)")
                style_figure(fig_ibi, 330)
                st.plotly_chart(fig_ibi, width="stretch")
            else:
                st.info("More detected peaks are needed to compute intervals. Try a lower peak sensitivity.")
        with b:
            if len(ibi) >= 2:
                adj = valid[:-1] & valid[1:]
                x_p, y_p = ibi[:-1][adj] * 1000, ibi[1:][adj] * 1000
                fig_p = go.Figure(go.Scatter(x=x_p, y=y_p, mode="markers",
                                             marker=dict(color=TEAL, size=6, opacity=0.7), name="IBI pairs"))
                if len(x_p):
                    lo_, hi_ = float(min(x_p.min(), y_p.min())), float(max(x_p.max(), y_p.max()))
                    fig_p.add_trace(go.Scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines",
                                               line=dict(color=MUTED, dash="dash"), name="Identity"))
                fig_p.update_layout(title="Poincaré plot", xaxis_title="IBI n (ms)", yaxis_title="IBI n+1 (ms)",
                                    hovermode="closest")
                style_figure(fig_p, 330)
                fig_p.update_layout(hovermode="closest")
                st.plotly_chart(fig_p, width="stretch")

        feat_rows = [
            ("Mean heart rate", fmt(metrics["mean_hr"], 1), "BPM"),
            ("Mean IBI", fmt(metrics["mean_ibi"] * 1000, 1), "ms"),
            ("SDNN", fmt(metrics["sdnn"] * 1000, 1), "ms"),
            ("RMSSD", fmt(metrics["rmssd"] * 1000, 1), "ms"),
            ("pNN50", fmt(metrics["pnn50"], 1), "%"),
            ("SD1 (short-term)", fmt(metrics["sd1"] * 1000, 1), "ms"),
            ("SD2 (long-term)", fmt(metrics["sd2"] * 1000, 1), "ms"),
            ("SD1/SD2", fmt(metrics["sd1"] / metrics["sd2"], 2) if np.isfinite(metrics["sd2"]) and metrics["sd2"] > 0 else "N/A", ""),
        ]
        body = "".join(
            f'<div style="display:flex;justify-content:space-between;border-bottom:1px solid {GRID};padding:9px 0;">'
            f'<span style="color:{MUTED};font-size:12px;">{l}</span>'
            f'<b style="color:{DARK};font-size:13px;">{v} {u if v != "N/A" else ""}</b></div>'
            for l, v, u in feat_rows)
        st.markdown(f'<div class="panel"><div class="panel-title">PULSE-RATE VARIABILITY FEATURES</div>{body}</div>',
                    unsafe_allow_html=True)
        st.caption("These come from PPG pulse intervals (pulse-rate variability), not ECG-derived HRV.")

    # ========================================================
    # WINDOWS & BASELINE
    # ========================================================
    with tab_win:
        if windows.empty:
            st.warning("Not enough data for the selected window length. Use a shorter window or a longer segment.")
        else:
            if base_info is None:
                st.warning("No usable baseline: the first windows failed the quality threshold or had no pulses. "
                           "Lower the minimum quality, add baseline windows, or crop the segment.")
            else:
                st.markdown(
                    f'<div class="panel"><div class="panel-title">PERSONAL BASELINE</div>'
                    f'HR <b>{base_info["hr"]:.1f} BPM</b> · RMSSD <b>{fmt(base_info["rmssd"], 1)} ms</b> '
                    f'(median of {base_info["n"]} good-quality window(s)). A window is "Elevated arousal" when HR is '
                    f'up ≥ {hr_up}% <i>and</i> RMSSD is down ≥ {rm_down}%.</div>', unsafe_allow_html=True)

            colors = [STATE_COLORS.get(s, MUTED) for s in windows["Relative State"]]
            x_mid = (windows["Window Start (s)"] + windows["Window End (s)"]) / 2

            t1, t2, t3 = st.tabs(["Heart rate", "Variability", "Quality"])
            with t1:
                f1 = go.Figure(go.Scatter(x=x_mid, y=windows["Mean HR (BPM)"], mode="lines+markers",
                                          line=dict(color=TEAL, width=2), connectgaps=False,
                                          marker=dict(size=11, color=colors, line=dict(color="white", width=1)),
                                          text=windows["Relative State"], name="Mean HR"))
                if base_info:
                    f1.add_hline(y=base_info["hr"], line_dash="dash", line_color=MUTED,
                                 annotation_text="Baseline")
                f1.update_layout(title="Mean HR per window (marker colour = relative state)",
                                 xaxis_title="Time (s)", yaxis_title="BPM")
                style_figure(f1, 340)
                st.plotly_chart(f1, width="stretch")
            with t2:
                f2 = go.Figure()
                f2.add_trace(go.Scatter(x=x_mid, y=windows["RMSSD (ms)"], mode="lines+markers", name="RMSSD",
                                        line=dict(color="#e0a34c", width=2), connectgaps=False))
                f2.add_trace(go.Scatter(x=x_mid, y=windows["SDNN (ms)"], mode="lines+markers", name="SDNN",
                                        line=dict(color="#087e91", width=2), connectgaps=False))
                if base_info and np.isfinite(base_info["rmssd"]):
                    f2.add_hline(y=base_info["rmssd"], line_dash="dash", line_color=MUTED,
                                 annotation_text="Baseline RMSSD")
                f2.update_layout(title="Pulse variability per window", xaxis_title="Time (s)", yaxis_title="ms")
                style_figure(f2, 340)
                st.plotly_chart(f2, width="stretch")
            with t3:
                f3 = go.Figure(go.Scatter(x=x_mid, y=windows["Quality Score"], mode="lines+markers",
                                          line=dict(color=TEAL, width=2.5), marker=dict(size=7)))
                f3.add_hline(y=min_quality, line_dash="dash", line_color="#d9534f",
                             annotation_text="Min quality")
                f3.update_layout(title="Heuristic quality per window", xaxis_title="Time (s)",
                                 yaxis_title="Score", yaxis=dict(range=[0, 105]))
                style_figure(f3, 340)
                st.plotly_chart(f3, width="stretch")

            if "Label" in windows.columns and windows["Label"].nunique() >= 2:
                st.markdown("#### Feature comparison by label")
                fig_l = make_subplots(rows=1, cols=3, subplot_titles=("Mean HR (BPM)", "RMSSD (ms)", "SDNN (ms)"))
                for i, colname in enumerate(["Mean HR (BPM)", "RMSSD (ms)", "SDNN (ms)"], start=1):
                    for lab in sorted(windows["Label"].unique()):
                        sub = windows[windows["Label"] == lab]
                        fig_l.add_trace(go.Box(y=sub[colname], name=str(lab), boxpoints="all",
                                               showlegend=(i == 1)), row=1, col=i)
                style_figure(fig_l, 340)
                fig_l.update_layout(hovermode="closest")
                st.plotly_chart(fig_l, width="stretch")
                st.caption("Each point is one window. With few windows, treat differences as descriptive only; "
                           "a stress classifier needs subject-wise validation.")

            st.markdown("#### Window feature table")
            st.dataframe(windows.round(3), width="stretch", hide_index=True)

    # ========================================================
    # EXPORT
    # ========================================================
    with tab_exp:
        section("DOWNLOADS")
        beats_df = pd.DataFrame({
            "Beat Time (s)": offset + peak_times,
            "IBI to Next (s)": np.append(ibi, np.nan) if len(peak_times) else [],
            "Valid": np.append(valid, False) if len(peak_times) else [],
        })
        summary_df = pd.DataFrame([
            {"Feature": "Mean HR (BPM)", "Value": safe_float(metrics["mean_hr"], 2)},
            {"Feature": "Mean IBI (ms)", "Value": safe_float(metrics["mean_ibi"] * 1000, 2)},
            {"Feature": "SDNN (ms)", "Value": safe_float(metrics["sdnn"] * 1000, 2)},
            {"Feature": "RMSSD (ms)", "Value": safe_float(metrics["rmssd"] * 1000, 2)},
            {"Feature": "pNN50 (%)", "Value": safe_float(metrics["pnn50"], 2)},
            {"Feature": "Spectral HR (BPM)", "Value": safe_float(spec_hr, 2)},
            {"Feature": "Detected peaks", "Value": str(len(peaks))},
            {"Feature": "Valid / total intervals", "Value": f"{metrics['n_valid']}/{metrics['n_total']}"},
            {"Feature": "Quality score", "Value": f"{q_score} ({q_label})"},
        ])
        processed_df = pd.DataFrame({"Time (s)": time_axis, "Raw PPG": raw_signal,
                                     "Filtered PPG": filtered_signal, "Haar Approximation": haar_signal})
        settings = {
            "source": src_name, "signal_column": signal_col, "label_column": label_col,
            "sampling_rate_hz": fs, "segment_s": [seg_range[0], seg_range[1]],
            "filter": filter_mode, "band_hz": [band_lo, band_hi], "sg_window_ms": sg_ms,
            "subsample_peaks": refine, "min_hr": min_hr, "max_hr": max_hr,
            "peak_sensitivity": prominence_factor, "reject_outliers": reject_on,
            "reject_pct": reject_pct, "window_s": window_seconds, "baseline_windows": baseline_n,
            "min_quality": min_quality, "hr_rise_pct": hr_up, "rmssd_drop_pct": rm_down,
        }

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            if not windows.empty:
                ml_df = windows.copy()
                ml_df.insert(0, "Source", src_name)
                st.download_button("⬇ Window features (ML-ready)", csv_bytes(ml_df),
                                   "ppg_window_features.csv", "text/csv")
        with e2:
            st.download_button("⬇ Beat table", csv_bytes(beats_df), "ppg_beats.csv", "text/csv")
        with e3:
            st.download_button("⬇ Processed signal", csv_bytes(processed_df), "ppg_processed_signal.csv", "text/csv")
        with e4:
            st.download_button("⬇ Settings (JSON)", json.dumps(settings, indent=2, default=str),
                               "ppg_settings.json", "application/json")

        st.markdown("#### Summary")
        st.dataframe(summary_df, width="stretch", hide_index=True)

        st.markdown("""
        **Research notes**
        - Heart rate alone cannot establish stress; the baseline comparison here is exploratory and personal.
        - SDNN/RMSSD are pulse-rate variability from PPG, not ECG-derived HRV.
        - Haar reconstruction is a NumPy-only approximation, not db4.
        - The quality score is heuristic, not a clinically validated index.
        - Stress classification requires labelled data, a validated model and subject-wise evaluation.
        """)

except Exception as exc:
    st.error(f"Unable to process this file: {exc}")
    st.info("Check that the CSV is valid, the selected column holds numeric PPG samples, "
            "and the sampling rate matches your dataset.")
