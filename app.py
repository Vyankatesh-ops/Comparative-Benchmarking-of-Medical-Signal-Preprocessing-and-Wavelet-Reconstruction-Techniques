
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.signal import find_peaks, savgol_filter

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
# THEME: TEAL + WHITE MEDICAL DASHBOARD
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --teal: #20b2b5;
    --teal-dark: #087e91;
    --navy: #31577d;
    --muted: #7188a3;
    --border: #d9e8ef;
    --background: #f5f9fb;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background) !important;
    color: var(--navy) !important;
}

/* Streamlit toolbar: keep above page content */
[data-testid="stHeader"] {
    background: #ffffff !important;
    height: 3.5rem !important;
    z-index: 999 !important;
}

[data-testid="stToolbar"] {
    background: #ffffff !important;
}

/* Main content: prevent top overlap */
.main .block-container {
    max-width: 1600px;
    width: 100%;
    padding-top: 4.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: clamp(1rem, 3vw, 3rem) !important;
    padding-right: clamp(1rem, 3vw, 3rem) !important;
}

/* General text */
.stApp p,
.stApp label,
.stApp li,
.stApp [data-testid="stMarkdownContainer"] {
    color: var(--navy);
}

h1, h2, h3, h4, h5 {
    color: var(--navy) !important;
    line-height: 1.35 !important;
    overflow-wrap: anywhere;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--navy);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #526e8c !important;
}

/* Sidebar input controls */
[data-testid="stSidebar"] input {
    color: var(--navy) !important;
    background: #ffffff !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    color: var(--navy) !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-top: 0.25rem;
    padding-bottom: 0.6rem;
}

/* Branding */
.brand {
    font-size: clamp(20px, 2vw, 27px);
    font-weight: 800;
    letter-spacing: 2px;
    color: var(--navy) !important;
    line-height: 1.4;
    padding: 0 0 14px;
}

.brand span {
    color: var(--teal) !important;
}

/* Hero banner */
.hero {
    background: linear-gradient(115deg, #20b2b5, #39b9ba);
    color: #ffffff !important;
    border-radius: 8px;
    padding: clamp(22px, 3vw, 40px);
    margin: 10px 0 25px;
    min-height: 205px;
    overflow: hidden;
    overflow-wrap: anywhere;
}

.hero h1 {
    color: #ffffff !important;
    font-size: clamp(25px, 3vw, 46px);
    line-height: 1.15 !important;
    font-weight: 800;
    margin: 0 0 12px;
}

.hero h3 {
    color: #ffffff !important;
    font-size: clamp(12px, 1.2vw, 16px);
    line-height: 1.6 !important;
    letter-spacing: 1px;
    margin: 0 0 12px;
}

.hero p {
    color: #ffffff !important;
    font-size: 14px;
    line-height: 1.7;
    max-width: 720px;
    margin-bottom: 0;
}

/* Section headings */
.section-title {
    font-size: 17px;
    letter-spacing: 2px;
    font-weight: 800;
    color: var(--navy) !important;
    margin: 15px 0 6px;
}

.section-line {
    height: 3px;
    width: 55px;
    background: var(--teal);
    margin-bottom: 18px;
}

/* Feature cards */
.feature-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 12px;
    min-height: 165px;
    text-align: center;
    margin-bottom: 12px;
}

.feature-icon {
    font-size: 31px;
    background: #eaf7f8;
    border-radius: 50%;
    width: 66px;
    height: 66px;
    line-height: 66px;
    margin: 0 auto 9px;
}

.feature-card h4 {
    color: var(--navy) !important;
    font-size: 15px;
    margin: 5px 0 8px;
}

.feature-card p {
    color: var(--muted) !important;
    font-size: 12px;
    margin: 0;
    line-height: 1.6;
}

/* Analytics panels */
.panel, .metric-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 15px;
    min-width: 0;
}

.panel-title {
    color: var(--navy) !important;
    font-weight: 800;
    font-size: 14px;
    letter-spacing: 1.2px;
    margin-bottom: 12px;
}

/* Metrics */
.metric-label {
    font-size: 12px;
    color: var(--muted) !important;
    font-weight: 600;
}

.metric-value {
    font-size: clamp(21px, 2vw, 27px);
    font-weight: 800;
    color: var(--navy) !important;
    margin: 7px 0;
    overflow-wrap: anywhere;
}

.metric-note, .small-note {
    color: var(--muted) !important;
    font-size: 12px;
    line-height: 1.7;
}

/* Buttons */
.stButton > button {
    background: var(--teal) !important;
    color: #ffffff !important;
    border: none;
    border-radius: 25px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover {
    background: var(--teal-dark) !important;
    color: #ffffff !important;
}

[data-testid="stDownloadButton"] button {
    background: #ffffff !important;
    border: 1px solid var(--teal) !important;
    color: var(--teal-dark) !important;
    border-radius: 8px;
}

/* Tables and tabs */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
}

.stTabs [data-baseweb="tab"] {
    color: var(--navy) !important;
}

/* Prevent charts and columns overflowing */
[data-testid="stPlotlyChart"],
[data-testid="stHorizontalBlock"],
[data-testid="column"] {
    min-width: 0 !important;
}

/* Responsive layout */
@media (max-width: 768px) {
    .main .block-container {
        padding-top: 4rem !important;
        padding-left: 0.8rem !important;
        padding-right: 0.8rem !important;
    }

    .hero {
        min-height: unset;
        padding: 22px 18px;
    }

    .hero h1 {
        font-size: 27px;
    }

    .hero h3 {
        font-size: 12px;
        letter-spacing: 0.5px;
    }

    .brand {
        font-size: 21px;
    }

    .panel {
        padding: 12px;
    }

    .feature-card {
        min-height: 150px;
        padding: 12px 8px;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
TEAL = "#20b2b5"
DARK = "#31577d"
MUTED = "#7188a3"
GRID = "#e4edf3"


def safe_float(value, digits=3):
    """Format numeric values without displaying NaN or infinity."""
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return f"{value:.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def style_figure(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Inter, sans-serif",
            color=DARK,
            size=11,
        ),
        margin=dict(l=45, r=20, t=50, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def quality_assessment(signal, valid_intervals, total_intervals):
    """
    Exploratory heuristic score, not a validated clinical SQI.
    """
    signal = np.asarray(signal, dtype=float)

    if len(signal) == 0:
        return 0, "Poor"

    spread = float(np.nanstd(signal))
    nonflat_score = 0.0 if spread < 1e-8 else 1.0

    interval_ratio = (
        valid_intervals / total_intervals
        if total_intervals > 0 else 0.0
    )
    interval_ratio = float(np.clip(interval_ratio, 0, 1))
    pulse_score = min(valid_intervals / 3.0, 1.0)

    score = int(round(
        60 * interval_ratio
        + 20 * nonflat_score
        + 20 * pulse_score
    ))
    score = int(np.clip(score, 0, 100))

    if score >= 80:
        label = "Good"
    elif score >= 50:
        label = "Review"
    else:
        label = "Poor"

    return score, label


def get_valid_intervals(peak_indices, fs, min_hr, max_hr):
    """Return pulse intervals that correspond to the configured HR range."""
    peak_times = np.asarray(peak_indices, dtype=float) / fs
    all_ibi = np.diff(peak_times)

    low_interval = 60.0 / max_hr
    high_interval = 60.0 / min_hr

    mask = (all_ibi >= low_interval) & (all_ibi <= high_interval)
    return peak_times, all_ibi, mask, all_ibi[mask]


def calculate_features(
    signal, peaks, fs, min_hr, max_hr
):
    signal = np.asarray(signal, dtype=float)

    peak_times, all_ibi, mask, valid_ibi = get_valid_intervals(
        peaks, fs, min_hr, max_hr
    )

    valid_count = len(valid_ibi)
    total_count = len(all_ibi)
    heart_rates = 60.0 / valid_ibi if valid_count else np.array([])

    mean_hr = float(np.mean(heart_rates)) if valid_count else np.nan
    mean_ibi = float(np.mean(valid_ibi)) if valid_count else np.nan

    sdnn = (
        float(np.std(valid_ibi, ddof=1))
        if valid_count >= 2 else np.nan
    )

    successive_differences = np.diff(valid_ibi)
    rmssd = (
        float(np.sqrt(np.mean(successive_differences ** 2)))
        if len(successive_differences) else np.nan
    )

    score, quality_label = quality_assessment(
        signal, valid_count, total_count
    )

    features = {
        "Mean Heart Rate (BPM)": mean_hr,
        "Mean Inter-beat Interval (s)": mean_ibi,
        "SDNN (s)": sdnn,
        "RMSSD (s)": rmssd,
        "Detected Peaks": int(len(peaks)),
        "Total Pulse Intervals": int(total_count),
        "Valid Pulse Intervals": int(valid_count),
        "Signal Mean": float(np.mean(signal)),
        "Signal Standard Deviation": float(np.std(signal)),
        "Signal Amplitude Range": float(np.ptp(signal)),
        "Signal Quality Score": score,
        "Signal Quality Label": quality_label,
    }

    return features, peak_times, all_ibi, mask, valid_ibi


def build_temporal_features(
    signal, peaks, fs, window_seconds, min_hr, max_hr
):
    """Compute pulse and signal features for consecutive windows."""
    duration = len(signal) / fs
    peak_times = np.asarray(peaks, dtype=float) / fs
    rows = []

    for start in np.arange(0, duration, window_seconds):
        end = min(start + window_seconds, duration)

        left = int(start * fs)
        right = min(int(end * fs), len(signal))
        segment = signal[left:right]

        if len(segment) < max(5, int(fs)):
            continue

        segment_peak_times = peak_times[
            (peak_times >= start) & (peak_times < end)
        ]

        ibi = np.diff(segment_peak_times)

        valid_ibi = ibi[
            (ibi >= 60.0 / max_hr)
            & (ibi <= 60.0 / min_hr)
        ]

        hr = 60.0 / valid_ibi if len(valid_ibi) else np.array([])

        sdnn = (
            float(np.std(valid_ibi, ddof=1))
            if len(valid_ibi) >= 2 else np.nan
        )

        differences = np.diff(valid_ibi)
        rmssd = (
            float(np.sqrt(np.mean(differences ** 2)))
            if len(differences) else np.nan
        )

        qscore, qlabel = quality_assessment(
            segment, len(valid_ibi), len(ibi)
        )

        rows.append({
            "Window Start (s)": round(float(start), 2),
            "Window End (s)": round(float(end), 2),
            "Mean HR (BPM)": (
                float(np.mean(hr)) if len(hr) else np.nan
            ),
            "Mean IBI (s)": (
                float(np.mean(valid_ibi))
                if len(valid_ibi) else np.nan
            ),
            "SDNN (s)": sdnn,
            "RMSSD (s)": rmssd,
            "Signal Mean": float(np.mean(segment)),
            "Signal SD": float(np.std(segment)),
            "Amplitude Range": float(np.ptp(segment)),
            "Detected Peaks": int(len(segment_peak_times)),
            "Quality Score": qscore,
            "Quality Label": qlabel,
        })

    return pd.DataFrame(rows)


def haar_approximation(signal, level=4):
    """NumPy-only Haar low-frequency approximation reconstruction.

    This is a Haar approximation, not a db4 wavelet transform.
    """
    x = np.asarray(signal, dtype=float)
    if len(x) < 2:
        return x.copy(), 0
    max_level = max(1, int(np.floor(np.log2(len(x)))))
    actual_level = min(max(1, int(level)), max_level)
    block = 2 ** actual_level
    pad = (-len(x)) % block
    padded = np.pad(x, (0, pad), mode="edge") if pad else x.copy()
    approximation = padded.copy()
    done = 0
    for _ in range(actual_level):
        if len(approximation) < 2:
            break
        approximation = (approximation[0::2] + approximation[1::2]) / np.sqrt(2.0)
        done += 1
    reconstructed = approximation.copy()
    for _ in range(done):
        reconstructed = np.repeat(reconstructed / np.sqrt(2.0), 2)
    return reconstructed[:len(x)], done


def csv_bytes(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8")


# ============================================================
# HEADER
# ============================================================
st.markdown(
    '<div class="brand">◉ PULSE<span>SENSE</span></div>',
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR SETTINGS
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Analysis Settings")
    st.caption("Configure your PPG processing parameters.")

    fs = st.number_input(
        "Sampling rate (Hz)",
        min_value=1,
        max_value=5000,
        value=125,
        step=1,
        help="Enter the actual sampling rate of your signal.",
    )

    window_seconds = st.slider(
        "Temporal analysis window (seconds)",
        min_value=10,
        max_value=300,
        value=30,
        step=10,
    )

    min_hr = st.slider(
        "Minimum plausible heart rate (BPM)",
        min_value=30,
        max_value=80,
        value=40,
    )

    max_hr = st.slider(
        "Maximum plausible heart rate (BPM)",
        min_value=120,
        max_value=220,
        value=200,
    )

    prominence_factor = st.slider(
        "Peak detection sensitivity",
        min_value=0.05,
        max_value=1.00,
        value=0.25,
        step=0.05,
        help="Peak prominence as a fraction of signal standard deviation.",
    )

    st.divider()
    st.markdown("### About this dashboard")
    st.markdown(
        '<p class="small-note">Exploratory PPG analysis. Results '
        'depend on the sampling rate, signal quality and peak detection '
        'settings.</p>',
        unsafe_allow_html=True,
    )


# ============================================================
# HERO BANNER
# ============================================================
st.markdown("""
<div class="hero">
    <h1>UNDERSTAND YOUR PULSE</h1>
    <h3>
        PPG SIGNAL QUALITY &nbsp; • &nbsp;
        PULSE VARIABILITY &nbsp; • &nbsp;
        TEMPORAL ANALYSIS
    </h3>
    <p>
        Upload PPG data to inspect raw, filtered and Haar-approximation waveforms,
        assess signal quality, extract pulse features and explore temporal trends.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# FEATURE CARDS
# ============================================================
st.markdown(
    '<div class="section-title">YOUR SIGNAL AT A GLANCE</div>'
    '<div class="section-line"></div>',
    unsafe_allow_html=True,
)

card_columns = st.columns(4)

cards = [
    ("👁️", "Signal Quality",
     "Review waveform quality and pulse detection reliability."),
    ("💓", "Mean Heart Rate",
     "Estimate heart rate from detected pulse intervals."),
    ("🫀", "Pulse Variability",
     "Explore SDNN, RMSSD and inter-beat intervals."),
    ("📈", "Temporal Trends",
     "Observe changes across consecutive time windows."),
]

for col, (icon, title, description) in zip(card_columns, cards):
    with col:
        st.markdown(f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# UPLOAD DATA
# ============================================================
st.markdown(
    '<div class="section-title">PPG DATA ANALYSIS</div>'
    '<div class="section-line"></div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload a CSV containing a PPG signal",
    type=["csv"],
    help="BIDMC signal files commonly contain a PLETH column.",
)

if uploaded_file is None:
    st.info(
        "Upload a CSV to begin. For BIDMC pulse analysis, select the "
        "PLETH column. RESP is a respiratory signal, not the PPG signal."
    )

    info1, info2 = st.columns(2)

    with info1:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">EXPECTED INPUT</div>
            A CSV file containing numeric PPG samples, for example the
            BIDMC PLETH signal.
        </div>
        """, unsafe_allow_html=True)

    with info2:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">EXPECTED OUTPUT</div>
            Filtered waveform, detected peaks, quality score,
            pulse-derived features, temporal trends and CSV downloads.
        </div>
        """, unsafe_allow_html=True)

    st.stop()


# ============================================================
# PROCESS CSV
# ============================================================
try:
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.astype(str).str.strip()

    if df.empty:
        st.error("The uploaded CSV contains no rows.")
        st.stop()

    numeric_candidates = []

    for column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.notna().sum() >= 5:
            numeric_candidates.append(column)

    if not numeric_candidates:
        st.error("No usable numeric signal column was found.")
        st.stop()

    preferred_names = [
        "PLETH", "PPG", "PPG_SIGNAL",
        "PLETHYSMOGRAPH", "PLETHYSMOGRAPHY",
    ]

    preferred_match = next(
        (
            col for name in preferred_names
            for col in numeric_candidates
            if col.strip().upper() == name.upper()
        ),
        numeric_candidates[0],
    )

    selected_column = st.selectbox(
        "Select the PPG signal column",
        options=numeric_candidates,
        index=numeric_candidates.index(preferred_match),
    )

    raw_series = pd.to_numeric(
        df[selected_column], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    missing_count = int(raw_series.isna().sum())

    # Interpolate missing samples.
    raw_series = raw_series.interpolate(limit_direction="both")
    # Keep all sample positions aligned with the time axis and peak indices.

    if len(raw_series) < max(10, int(fs * 5)):
        st.error(
            "The selected signal is too short. Provide at least "
            "approximately five seconds of data."
        )
        st.stop()

    if raw_series.isna().all():
        st.error("The selected column has no valid numeric samples.")
        st.stop()

    raw_signal = raw_series.to_numpy(dtype=float)

    if not np.all(np.isfinite(raw_signal)):
        st.error("The signal contains invalid numeric values.")
        st.stop()

    # Remove baseline offset for easier visualization.
    raw_signal = raw_signal - np.median(raw_signal)

    # --------------------------------------------------------
    # SMOOTHING
    # --------------------------------------------------------
    desired_window = max(5, int(round(fs * 0.15)))

    if desired_window % 2 == 0:
        desired_window += 1

    largest_odd = (
        len(raw_signal)
        if len(raw_signal) % 2 == 1
        else len(raw_signal) - 1
    )

    smooth_window = min(desired_window, largest_odd)

    if smooth_window >= 5:
        filtered_signal = savgol_filter(
            raw_signal,
            window_length=smooth_window,
            polyorder=min(3, smooth_window - 2),
        )
    else:
        filtered_signal = raw_signal.copy()

    # NumPy-only Haar approximation for a low-frequency reconstruction.
    haar_level = int(st.sidebar.slider("Haar approximation level", 1, 6, 4))
    haar_signal, actual_haar_level = haar_approximation(filtered_signal, haar_level)

    # --------------------------------------------------------
    # PEAK DETECTION
    # --------------------------------------------------------
    minimum_distance = max(1, int(fs * 60.0 / max_hr))

    prominence = max(
        float(np.std(filtered_signal)) * prominence_factor,
        1e-8,
    )

    peaks, peak_properties = find_peaks(
        filtered_signal,
        distance=minimum_distance,
        prominence=prominence,
    )
    # Defensive bounds check prevents index-out-of-range plotting errors.
    peaks = np.asarray(peaks, dtype=int)
    peaks = peaks[(peaks >= 0) & (peaks < len(filtered_signal))]

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------
    features, peak_times, all_ibi, valid_mask, valid_ibi = (
        calculate_features(
            filtered_signal,
            peaks,
            fs,
            min_hr,
            max_hr,
        )
    )

    quality_score = int(features["Signal Quality Score"])
    quality_label = features["Signal Quality Label"]

    duration = len(filtered_signal) / fs
    time_axis = np.arange(len(filtered_signal)) / fs

    # --------------------------------------------------------
    # TEMPORAL FEATURES
    # --------------------------------------------------------
    temporal_df = build_temporal_features(
        filtered_signal,
        peaks,
        fs,
        window_seconds,
        min_hr,
        max_hr,
    )

    # ========================================================
    # TOP METRIC CARDS
    # ========================================================
    st.markdown("### Analysis Summary")

    m1, m2, m3, m4 = st.columns(4)

    mean_hr = features["Mean Heart Rate (BPM)"]
    rmssd_ms = (
        features["RMSSD (s)"] * 1000
        if np.isfinite(features["RMSSD (s)"])
        else np.nan
    )

    metric_items = [
        (
            m1, "SIGNAL QUALITY",
            f"{quality_score}/100",
            quality_label,
            "Heuristic quality score",
        ),
        (
            m2, "MEAN HEART RATE",
            (
                f"{safe_float(mean_hr, 1)} BPM"
                if np.isfinite(mean_hr) else "N/A"
            ),
            "From pulse intervals",
            "Estimate, not a diagnosis",
        ),
        (
            m3, "RMSSD",
            f"{safe_float(rmssd_ms, 1)} ms",
            "Pulse variability estimate",
            "Short recordings may be unreliable",
        ),
        (
            m4, "RECORDING DURATION",
            f"{duration:.1f} s",
            f"{len(peaks)} detected peaks",
            f"{len(filtered_signal):,} samples",
        ),
    ]

    for col, label, value, note, footnote in metric_items:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div style="color:{TEAL};font-size:12px;font-weight:700;">
                    {note}
                </div>
                <div class="metric-note">{footnote}</div>
            </div>
            """, unsafe_allow_html=True)

    # ========================================================
    # PPG SIGNAL + QUALITY GAUGE
    # ========================================================
    st.markdown("### Signal Inspection")

    signal_col, quality_col = st.columns([2.1, 1])

    with signal_col:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">〰 PPG SIGNAL — RAW VS FILTERED</div>
        """, unsafe_allow_html=True)

        fig_signal = go.Figure()

        fig_signal.add_trace(go.Scattergl(
            x=time_axis,
            y=raw_signal,
            mode="lines",
            name="Raw signal",
            line=dict(color="#8bcfd2", width=1),
        ))

        fig_signal.add_trace(go.Scattergl(
            x=time_axis,
            y=filtered_signal,
            mode="lines",
            name="Filtered signal",
            line=dict(color=TEAL, width=1.7),
        ))

        fig_signal.add_trace(go.Scattergl(
            x=time_axis,
            y=haar_signal,
            mode="lines",
            name=f"Haar approximation (level {actual_haar_level})",
            line=dict(color="#2ca02c", width=1.5, dash="dash"),
        ))

        if len(peaks):
            fig_signal.add_trace(go.Scattergl(
                x=peaks / fs,
                y=filtered_signal[peaks],
                mode="markers",
                name="Detected peaks",
                marker=dict(color="#087e91", size=6),
            ))

        fig_signal.update_layout(
            title="Pulse waveform and detected peaks",
            xaxis_title="Time (seconds)",
            yaxis_title="Amplitude (relative units)",
        )

        style_figure(fig_signal, 360)
        st.plotly_chart(fig_signal, width="stretch")

        st.markdown("</div>", unsafe_allow_html=True)

    with quality_col:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">🛡 SIGNAL QUALITY</div>
        """, unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=quality_score,
            number={
                "suffix": "/100",
                "font": {"size": 32, "color": DARK},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": MUTED,
                },
                "bar": {"color": TEAL},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#f8e8e8"},
                    {"range": [50, 80], "color": "#fff3d7"},
                    {"range": [80, 100], "color": "#e4f6f5"},
                ],
                "threshold": {
                    "line": {"color": DARK, "width": 3},
                    "thickness": 0.8,
                    "value": 80,
                },
            },
            title={"text": quality_label},
        ))

        gauge.update_layout(
            height=260,
            paper_bgcolor="white",
            margin=dict(l=15, r=15, t=40, b=15),
        )

        st.plotly_chart(gauge, width="stretch")

        st.markdown(
            f"""
            <p class="small-note">
                Missing values handled: {missing_count}<br>
                Detected peaks: {len(peaks)}<br>
                Valid pulse intervals: {len(valid_ibi)}/{len(all_ibi)}
            </p>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("</div>", unsafe_allow_html=True)

    # ========================================================
    # PULSE INTERVALS + FEATURE SUMMARY
    # ========================================================
    st.markdown("### Pulse Interval Analysis")

    interval_col, feature_col = st.columns([1.5, 1])

    with interval_col:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">PULSE INTERVAL TREND</div>
        """, unsafe_allow_html=True)

        if len(all_ibi):
            interval_midpoints = (
                peak_times[:-1] + all_ibi / 2
            )

            fig_ibi = go.Figure()

            fig_ibi.add_trace(go.Scatter(
                x=interval_midpoints,
                y=all_ibi,
                mode="lines+markers",
                name="IBI",
                line=dict(color=TEAL, width=2),
                marker=dict(size=5),
            ))

            fig_ibi.update_layout(
                title="Inter-beat intervals",
                xaxis_title="Time (seconds)",
                yaxis_title="Interval (seconds)",
            )

            style_figure(fig_ibi, 310)
            st.plotly_chart(fig_ibi, width="stretch")
        else:
            st.info("More detected peaks are needed to calculate intervals.")

        st.markdown("</div>", unsafe_allow_html=True)

    with feature_col:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">PHYSIOLOGICAL FEATURES</div>
        """, unsafe_allow_html=True)

        feature_rows = [
            ("Mean heart rate", features["Mean Heart Rate (BPM)"], "BPM"),
            ("Mean IBI", features["Mean Inter-beat Interval (s)"], "s"),
            ("SDNN", features["SDNN (s)"], "s"),
            ("RMSSD", features["RMSSD (s)"], "s"),
            (
                "Signal standard deviation",
                features["Signal Standard Deviation"],
                "relative units",
            ),
            (
                "Amplitude range",
                features["Signal Amplitude Range"],
                "relative units",
            ),
        ]

        for label, value, unit in feature_rows:
            value_text = safe_float(value)

            st.markdown(
                f"""
                <div style="
                    display:flex;
                    justify-content:space-between;
                    gap:10px;
                    border-bottom:1px solid {GRID};
                    padding:10px 0;">
                    <span style="color:{MUTED};font-size:12px;">
                        {label}
                    </span>
                    <b style="color:{DARK};font-size:13px;">
                        {value_text} {unit if value_text != "N/A" else ""}
                    </b>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # ========================================================
    # TEMPORAL VARIABILITY ANALYSIS
    # ========================================================
    st.markdown(
        '<div class="section-title">TEMPORAL VARIABILITY ANALYSIS</div>'
        '<div class="section-line"></div>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    <p class="small-note">
        The recording is split into consecutive time windows. Compare
        heart rate, pulse variability and signal quality across windows.
    </p>
    """, unsafe_allow_html=True)

    if temporal_df.empty:
        st.warning(
            "There is not enough data for the selected temporal window. "
            "Try a shorter window or upload a longer recording."
        )
    else:
        tab_hr, tab_variability, tab_quality = st.tabs([
            "Heart Rate Trend",
            "Variability Trend",
            "Quality Over Time",
        ])

        with tab_hr:
            fig_hr = go.Figure()

            fig_hr.add_trace(go.Scatter(
                x=temporal_df["Window Start (s)"],
                y=temporal_df["Mean HR (BPM)"],
                mode="lines+markers",
                name="Mean HR",
                line=dict(color=TEAL, width=2.5),
                marker=dict(size=7),
                connectgaps=False,
            ))

            fig_hr.update_layout(
                title="Heart rate across time windows",
                xaxis_title="Window start (seconds)",
                yaxis_title="Mean heart rate (BPM)",
            )

            style_figure(fig_hr, 330)
            st.plotly_chart(fig_hr, width="stretch")

        with tab_variability:
            fig_var = go.Figure()

            fig_var.add_trace(go.Scatter(
                x=temporal_df["Window Start (s)"],
                y=temporal_df["SDNN (s)"],
                mode="lines+markers",
                name="SDNN",
                line=dict(color="#087e91", width=2),
                connectgaps=False,
            ))

            fig_var.add_trace(go.Scatter(
                x=temporal_df["Window Start (s)"],
                y=temporal_df["RMSSD (s)"],
                mode="lines+markers",
                name="RMSSD",
                line=dict(color="#e0a34c", width=2),
                connectgaps=False,
            ))

            fig_var.update_layout(
                title="Pulse variability across time windows",
                xaxis_title="Window start (seconds)",
                yaxis_title="Variability (seconds)",
            )

            style_figure(fig_var, 330)
            st.plotly_chart(fig_var, width="stretch")

        with tab_quality:
            fig_quality = go.Figure()

            fig_quality.add_trace(go.Scatter(
                x=temporal_df["Window Start (s)"],
                y=temporal_df["Quality Score"],
                mode="lines+markers",
                name="Quality score",
                line=dict(color=TEAL, width=2.5),
                marker=dict(size=7),
            ))

            fig_quality.add_hline(
                y=80,
                line_dash="dash",
                line_color="#66b6a7",
                annotation_text="Good quality guide",
            )

            fig_quality.update_layout(
                title="Heuristic signal quality across time windows",
                xaxis_title="Window start (seconds)",
                yaxis_title="Quality score (0–100)",
                yaxis=dict(range=[0, 105]),
            )

            style_figure(fig_quality, 330)
            st.plotly_chart(fig_quality, width="stretch")

        st.markdown("#### Temporal Feature Table")

        st.dataframe(
            temporal_df.round(4),
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "⬇ Download Temporal Features CSV",
            data=csv_bytes(temporal_df),
            file_name="ppg_temporal_features.csv",
            mime="text/csv",
        )

    # ========================================================
    # COMPLETE FEATURE SUMMARY
    # ========================================================
    st.markdown(
        '<div class="section-title">COMPLETE ANALYSIS RESULTS</div>'
        '<div class="section-line"></div>',
        unsafe_allow_html=True,
    )

    summary_df = pd.DataFrame([
        {
            "Feature": key,
            "Value": (
                value
                if isinstance(value, str)
                else safe_float(value, 4)
                if isinstance(value, (float, np.floating))
                else str(value)
            ),
        }
        for key, value in features.items()
    ])

    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
    )

    download_col1, download_col2 = st.columns(2)

    with download_col1:
        st.download_button(
            "⬇ Download Summary Features",
            data=csv_bytes(summary_df),
            file_name="ppg_feature_summary.csv",
            mime="text/csv",
        )

    with download_col2:
        processed_df = pd.DataFrame({
            "Time (s)": time_axis,
            "Raw PPG": raw_signal,
            "Filtered PPG": filtered_signal,
            "Haar Approximation": haar_signal,
        })

        st.download_button(
            "⬇ Download Processed Signal",
            data=csv_bytes(processed_df),
            file_name="ppg_processed_signal.csv",
            mime="text/csv",
        )

    # ========================================================
    # RESULT INTERPRETATION
    # ========================================================
    st.markdown("### How to Interpret the Results")

    if quality_label == "Good":
        st.success(
            "The heuristic signal quality score is high. Inspect the "
            "waveform and detected peaks before interpreting the features."
        )
    elif quality_label == "Review":
        st.warning(
            "Some parts of the signal may be unreliable. Review peak "
            "locations and interval outliers before interpreting results."
        )
    else:
        st.error(
            "The heuristic signal quality score is low. Check the selected "
            "column, sampling rate, waveform and peak detection settings."
        )

    st.markdown("""
    **Research notes**

    - Heart rate alone cannot establish whether a person is stressed.
    - SDNN and RMSSD here are calculated from PPG pulse intervals.
      They are pulse-rate variability estimates, not ECG-derived HRV.
    - Haar reconstruction uses a NumPy-only approximation to avoid PyWavelets DLL issues; it is not db4.
    - The quality score is heuristic, not a clinically validated index.
    - Stress classification requires appropriately labelled data,
      a validated model, and careful subject-wise evaluation.
    """)

except Exception as exc:
    st.error(f"Unable to process this file: {exc}")
    st.info(
        "Check that the CSV is valid, the selected column contains numeric "
        "PPG samples, and the sampling rate matches your dataset."
    )