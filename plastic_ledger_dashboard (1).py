"""
PLASTIC LEDGER — Environmental Forensic AI Dashboard
Streamlit Python conversion of the React dashboard

Install & Run:
    pip install streamlit plotly numpy pandas
    streamlit run plastic_ledger_dashboard.py
"""

import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
#  THEME CONSTANTS
# ─────────────────────────────────────────────
ACCENT  = "#00FFB2"
ACCENT2 = "#FF4B6E"
ACCENT3 = "#4BAAFF"
BG      = "#060E1B"
MID     = "#243347"
BRIGHT  = "#E8F4FF"
DIM     = "#1A2332"

PIE_COLORS = [ACCENT, ACCENT2, ACCENT3, "#FFD166", "#A78BFA", "#64748b"]

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#070F1C",
    font=dict(color="#6B8CAE", family="monospace", size=11),
    margin=dict(l=40, r=20, t=30, b=30),
    xaxis=dict(gridcolor="#0F2040", linecolor="#2A4060", zerolinecolor="#0F2040"),
    yaxis=dict(gridcolor="#0F2040", linecolor="#2A4060", zerolinecolor="#0F2040"),
)

# ─────────────────────────────────────────────
#  SIMULATED DATA  (mirrors the JS generateClusters)
# ─────────────────────────────────────────────
def rng(s: float) -> float:
    x = math.sin(s) * 10000
    return x - math.floor(x)

def generate_clusters(seed: int = 42):
    polymers = ["PET", "HDPE", "PP", "PS", "Nylon", "LDPE"]
    sources  = ["Cooum River", "Adyar Estuary", "Ennore Creek", "Buckingham Canal"]
    stages   = ["Fresh", "Early Weathering", "Moderate Degradation",
                "Advanced Weathering", "Severely Degraded"]
    rows = []
    for i in range(7):
        rows.append({
            "id":          f"C{i:03d}",
            "lat":         round(13.08 + (rng(seed + i * 7) - 0.5) * 1.2, 5),
            "lon":         round(80.27 + (rng(seed + i * 3) - 0.5) * 1.2, 5),
            "area_m2":     round(rng(seed + i * 11) * 12000 + 800),
            "confidence":  round(0.72 + rng(seed + i * 5) * 0.24, 3),
            "polymer":     polymers[i % len(polymers)],
            "age_months":  round(6 + rng(seed + i * 17) * 78),
            "source":      sources[i % len(sources)],
            "ndpi":        round(0.18 + rng(seed + i * 13) * 0.42, 3),
            "stage":       stages[int(rng(seed + i * 9) * 5)],
        })
    return pd.DataFrame(rows)

CLUSTERS = generate_clusters()

POLYMER_DIST = pd.DataFrame([
    {"name": "PET",   "value": 34.2},
    {"name": "HDPE",  "value": 21.7},
    {"name": "PP",    "value": 18.4},
    {"name": "PS",    "value": 11.9},
    {"name": "Nylon", "value":  7.3},
    {"name": "Other", "value":  6.5},
])

MONTHLY_TREND = pd.DataFrame([
    {"month": "Aug", "clusters": 142, "area": 8.4},
    {"month": "Sep", "clusters": 156, "area": 9.1},
    {"month": "Oct", "clusters": 171, "area": 10.2},
    {"month": "Nov", "clusters": 148, "area": 8.7},
    {"month": "Dec", "clusters": 163, "area": 9.8},
    {"month": "Jan", "clusters": 187, "area": 11.4},
])

DEGRADATION_CURVE = pd.DataFrame([
    {
        "month":        t * 4,
        "carbonyl":     round(2.5 * (1 - math.exp(-0.018 * t * 4)), 3),
        "reflectance":  round(math.exp(-0.008 * t * 4), 3),
        "fragmentation":round(1 / (1 + math.exp(-(t * 4 - 48) / 12)), 3),
    }
    for t in range(20)
])

BACKTRACK_SOURCES = [
    {"name": "Cooum River",     "lat": 13.083, "lon": 80.299, "prob": 0.284, "dist_km": 12.4},
    {"name": "Adyar Estuary",   "lat": 12.997, "lon": 80.258, "prob": 0.197, "dist_km": 18.7},
    {"name": "Ennore Creek",    "lat": 13.226, "lon": 80.318, "prob": 0.152, "dist_km":  8.9},
    {"name": "Buckingham Canal","lat": 13.150, "lon": 80.305, "prob": 0.098, "dist_km": 22.3},
]

SPECTRAL_RADAR = pd.DataFrame([
    {"band": "B2 Blue",  "PET": 65, "HDPE": 45, "PP": 55, "Algae": 80},
    {"band": "B3 Green", "PET": 60, "HDPE": 50, "PP": 60, "Algae": 90},
    {"band": "B4 Red",   "PET": 55, "HDPE": 55, "PP": 65, "Algae": 70},
    {"band": "B8 NIR",   "PET": 72, "HDPE": 68, "PP": 74, "Algae": 95},
    {"band": "B8A NIR",  "PET": 75, "HDPE": 70, "PP": 76, "Algae": 88},
    {"band": "B11 SWIR1","PET": 88, "HDPE": 82, "PP": 85, "Algae": 30},
    {"band": "B12 SWIR2","PET": 82, "HDPE": 78, "PP": 80, "Algae": 18},
])

AGE_DIST = pd.DataFrame([
    {"range": "0–6 mo",  "pct": 18.3},
    {"range": "6–12 mo", "pct": 24.7},
    {"range": "1–3 yr",  "pct": 31.4},
    {"range": "3–6 yr",  "pct": 17.9},
    {"range": "6+ yr",   "pct":  7.7},
])

METRICS = {
    "segmentation_iou":      0.823,
    "classification_accuracy": 0.891,
    "source_error_km":       14.2,
    "age_mae_months":         5.7,
}

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Plastic Ledger",
    page_icon="♻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  GLOBAL CSS  (dark theme)
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Exo+2:wght@400;600;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {{
    background-color: {BG} !important;
    color: {BRIGHT};
    font-family: 'Space Mono', monospace;
}}
[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{ background: #040C17; }}

/* Hide Streamlit branding */
#MainMenu, footer, header {{ visibility: hidden; }}

/* Tab styling */
[data-baseweb="tab-list"] {{
    background: #040C17 !important;
    border-bottom: 1px solid {DIM};
    gap: 0;
}}
[data-baseweb="tab"] {{
    color: #4A6A8A !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 2px !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    padding: 12px 18px !important;
}}
[aria-selected="true"][data-baseweb="tab"] {{
    color: {ACCENT} !important;
    border-bottom: 2px solid {ACCENT} !important;
    background: {MID} !important;
}}

/* Metric cards */
[data-testid="metric-container"] {{
    background: {MID};
    border: 1px solid {ACCENT}33;
    border-radius: 8px;
    padding: 18px 22px;
}}
[data-testid="stMetricValue"] {{
    color: {ACCENT} !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 2rem !important;
}}
[data-testid="stMetricLabel"] {{
    color: #6B8CAE !important;
    font-size: 11px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase;
}}

/* Dataframe */
[data-testid="stDataFrame"] {{ background: {MID}; border-radius: 8px; }}

/* Scrollbar */
::-webkit-scrollbar {{ width: 4px; }}
::-webkit-scrollbar-track {{ background: #0A1522; }}
::-webkit-scrollbar-thumb {{ background: {ACCENT}44; border-radius: 2px; }}

/* Code blocks */
.stCode > div {{ background: #070F1C !important; font-size: 10px; color: #4A8A6A; }}

/* Progress bar */
.stProgress > div > div > div {{ background: {ACCENT} !important; }}

.card {{
    background: {MID};
    border: 1px solid {ACCENT}18;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 0;
}}
.stat-top-border {{
    position: relative;
    background: {MID};
    border: 1px solid {ACCENT}33;
    border-radius: 8px;
    padding: 18px 22px;
    overflow: hidden;
}}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HELPER COMPONENTS
# ─────────────────────────────────────────────
def glow_badge(text: str, color: str = ACCENT) -> str:
    return (f'<span style="background:{color}22;color:{color};border:1px solid {color}44;'
            f'border-radius:4px;padding:2px 8px;font-size:11px;font-family:monospace;'
            f'letter-spacing:1px">{text}</span>')

def section_header(title: str, sub: str = "", badge: str = ""):
    badge_html = glow_badge(badge) if badge else ""
    st.markdown(
        f'<div style="margin-bottom:14px">'
        f'<span style="color:{BRIGHT};font-size:16px;font-weight:700;letter-spacing:0.5px">{title}</span> '
        f'{badge_html}'
        f'{"<br/>" + chr(8203) + f"<span style=color:#6B8CAE;font-size:12px>" + sub + "</span>" if sub else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )

def stat_card(label: str, value, unit: str = "", sub: str = "", color: str = ACCENT):
    st.markdown(
        f'<div class="stat-top-border">'
        f'<div style="position:absolute;top:0;left:0;right:0;height:2px;'
        f'background:linear-gradient(90deg,transparent,{color},transparent)"></div>'
        f'<div style="color:#6B8CAE;font-size:11px;letter-spacing:2px;text-transform:uppercase;margin-bottom:6px">{label}</div>'
        f'<span style="font-size:32px;font-weight:800;color:{color};font-family:Space Mono,monospace;line-height:1">{value}</span>'
        f'{"<span style=color:#6B8CAE;font-size:13px> " + unit + "</span>" if unit else ""}'
        f'{"<div style=color:#4A6480;font-size:11px;margin-top:4px>" + sub + "</div>" if sub else ""}'
        f'</div>',
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown(f"""
<div style="background:#040C17;border-bottom:1px solid {ACCENT}22;
            padding:12px 0 12px 0;display:flex;align-items:center;gap:20px;margin-bottom:0">
  <div style="display:flex;align-items:center;gap:10px">
    <div style="width:32px;height:32px;border-radius:6px;background:linear-gradient(135deg,{ACCENT}33,{ACCENT}11);
                border:1px solid {ACCENT}44;display:inline-flex;align-items:center;
                justify-content:center;font-size:18px">♻</div>
    <div>
      <div style="font-size:18px;font-weight:800;font-family:Exo 2,sans-serif;letter-spacing:3px;color:{ACCENT}">
        PLASTIC LEDGER
      </div>
      <div style="font-size:9px;color:#3A5A7A;letter-spacing:4px;margin-top:-2px">
        ENVIRONMENTAL FORENSIC AI
      </div>
    </div>
  </div>
  <div style="flex:1"></div>
  <div style="display:flex;gap:32px;align-items:center">
    <div style="text-align:center">
      <div style="color:{ACCENT};font-size:18px;font-weight:700;font-family:Space Mono,monospace">1,847</div>
      <div style="color:#3A5A7A;font-size:9px;letter-spacing:2px">CLUSTERS</div>
    </div>
    <div style="text-align:center">
      <div style="color:{ACCENT3};font-size:18px;font-weight:700;font-family:Space Mono,monospace">14.8 km²</div>
      <div style="color:#3A5A7A;font-size:9px;letter-spacing:2px">AREA</div>
    </div>
    <div style="text-align:center">
      <div style="color:{ACCENT2};font-size:18px;font-weight:700;font-family:Space Mono,monospace">4</div>
      <div style="color:#3A5A7A;font-size:9px;letter-spacing:2px">SOURCES</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:6px;margin-left:20px">
    <div style="width:7px;height:7px;border-radius:50%;background:{ACCENT};box-shadow:0 0 8px {ACCENT}"></div>
    <span style="color:#4A7A5A;font-size:10px;letter-spacing:1px">SENTINEL-2 · LIVE</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tabs = st.tabs(["OVERVIEW", "SEGMENTATION", "POLYMER ID", "BACKTRACKING",
                "DEGRADATION", "METRICS", "PIPELINE"])

# ═══════════════════════════════════════════════
#  TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════
with tabs[0]:
    # Stat row
    c1, c2, c3, c4 = st.columns(4)
    with c1:  stat_card("Scenes Processed",  "142",   sub="Last 6 months",          color=ACCENT)
    with c2:  stat_card("Clusters Detected", "1,847", unit="events", sub="↑ 18% vs prev month", color=ACCENT3)
    with c3:  stat_card("Dominant Polymer",  "PET",   sub="34.2% of all detections", color=ACCENT2)
    with c4:  stat_card("Mean Plastic Age",  "23.4",  unit="months", sub="±5.7 MAE", color="#FFD166")

    st.markdown("<br>", unsafe_allow_html=True)

    # Map + Cluster table
    col_map, col_list = st.columns([1.5, 1])

    with col_map:
        st.markdown(f'<div class="card">', unsafe_allow_html=True)
        section_header("Satellite Detection Map",
                       "Bay of Bengal — Sentinel-2 MSI (12-band)", "NIR+SWIR")

        fig_map = go.Figure()
        # Ocean background
        fig_map.add_shape(type="rect", x0=80.1, x1=80.5, y0=12.8, y1=13.4,
                          fillcolor="#050D1A", line_color="#0F2040")
        # Coastline
        fig_map.add_trace(go.Scatter(
            x=[80.44, 80.42, 80.44, 80.40], y=[12.8, 13.0, 13.2, 13.4],
            mode="lines", line=dict(color="#1A3A5C", width=2), showlegend=False, hoverinfo="skip"
        ))
        # Current flow lines
        for y_base in np.arange(12.82, 13.4, 0.08):
            xs = np.linspace(80.1, 80.48, 40)
            ys = y_base + np.sin(xs * 8 + y_base * 3) * 0.005
            fig_map.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(color="#0A4060", width=0.6), showlegend=False, hoverinfo="skip"
            ))
        # Source markers
        for s in BACKTRACK_SOURCES:
            fig_map.add_trace(go.Scatter(
                x=[s["lon"]], y=[s["lat"]],
                mode="markers+text",
                marker=dict(size=s["prob"] * 40 + 8, color=ACCENT2,
                            opacity=0.8, symbol="circle",
                            line=dict(color=ACCENT2, width=1)),
                text=[s["name"].split()[0]],
                textposition="top right",
                textfont=dict(color=BRIGHT, size=9, family="monospace"),
                name=s["name"],
                hovertemplate=f"<b>{s['name']}</b><br>P(source)={s['prob']*100:.1f}%<br>Dist: {s['dist_km']} km<extra></extra>",
            ))
        # Plastic clusters
        fig_map.add_trace(go.Scatter(
            x=CLUSTERS["lon"], y=CLUSTERS["lat"],
            mode="markers+text",
            marker=dict(
                size=np.sqrt(CLUSTERS["area_m2"] / 1000) * 3 + 6,
                color=ACCENT, opacity=0.85,
                line=dict(color=ACCENT, width=1),
            ),
            text=CLUSTERS["id"],
            textposition="middle center",
            textfont=dict(color="#050D1A", size=8, family="monospace"),
            name="Plastic Clusters",
            customdata=np.stack([
                CLUSTERS["polymer"], CLUSTERS["age_months"],
                CLUSTERS["area_m2"], CLUSTERS["confidence"],
                CLUSTERS["source"], CLUSTERS["ndpi"],
            ], axis=-1),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Polymer: %{customdata[0]}<br>"
                "Age: %{customdata[1]} months<br>"
                "Area: %{customdata[2]:,.0f} m²<br>"
                "Confidence: %{customdata[3]:.1%}<br>"
                "Source: %{customdata[4]}<br>"
                "NDPI: %{customdata[5]}<extra></extra>"
            ),
        ))
        fig_map.update_layout(
            **PLOTLY_LAYOUT,
            height=340,
            xaxis=dict(range=[80.1, 80.5], gridcolor="#0F2040",
                       title=dict(text="Longitude", font=dict(color="#4A6480", size=10))),
            yaxis=dict(range=[12.8, 13.4], gridcolor="#0F2040",
                       title=dict(text="Latitude", font=dict(color="#4A6480", size=10))),
            legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"),
            showlegend=True,
        )
        st.plotly_chart(fig_map, use_container_width=True)
        st.markdown(f'<span style="color:#3A5A7A;font-size:10px">Hover clusters to inspect · NDPI threshold: 0.20 · Resolution: 10m</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_list:
        st.markdown(f'<div class="card">', unsafe_allow_html=True)
        section_header("Detected Clusters", f"{len(CLUSTERS)} active detections")
        df_display = CLUSTERS[["id", "polymer", "source", "area_m2", "confidence", "ndpi"]].copy()
        df_display["area_km²"] = (df_display["area_m2"] / 1000).round(1)
        df_display["conf%"]    = (df_display["confidence"] * 100).round(0).astype(int)
        st.dataframe(
            df_display[["id", "polymer", "area_km²", "conf%", "ndpi"]],
            use_container_width=True, hide_index=True, height=320,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Monthly trend + Polymer dist
    col_trend, col_pie = st.columns([1.6, 1])

    with col_trend:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Monthly Detection Trend", "Cluster count & plastic area")
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(go.Scatter(
            x=MONTHLY_TREND["month"], y=MONTHLY_TREND["clusters"],
            fill="tozeroy", mode="lines+markers",
            line=dict(color=ACCENT, width=2),
            marker=dict(color=ACCENT, size=5),
            fillcolor=ACCENT + "22", name="Clusters",
        ), secondary_y=False)
        fig_trend.add_trace(go.Scatter(
            x=MONTHLY_TREND["month"], y=MONTHLY_TREND["area"],
            fill="tozeroy", mode="lines+markers",
            line=dict(color=ACCENT3, width=2),
            marker=dict(color=ACCENT3, size=5),
            fillcolor=ACCENT3 + "22", name="Area km²",
        ), secondary_y=True)
        fig_trend.update_layout(**PLOTLY_LAYOUT, height=220,
                                legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"))
        fig_trend.update_yaxes(gridcolor="#0F2040", secondary_y=False)
        fig_trend.update_yaxes(gridcolor="#0F2040", secondary_y=True)
        st.plotly_chart(fig_trend, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_pie:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Polymer Distribution", "By mass fraction detected")
        fig_pie = go.Figure(go.Pie(
            labels=POLYMER_DIST["name"], values=POLYMER_DIST["value"],
            hole=0.55, marker=dict(colors=PIE_COLORS),
            textfont=dict(color=BRIGHT, size=10, family="monospace"),
        ))
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=220,
                              legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
#  TAB 2 — SEGMENTATION
# ═══════════════════════════════════════════════
with tabs[1]:
    col_ndpi, col_arch = st.columns(2)

    with col_ndpi:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("NDPI Spatial Heatmap",
                       "NDPI = (SWIR1 − NIR) / (SWIR1 + NIR)", "28×28 grid")
        # Generate NDPI grid
        np.random.seed(42)
        SIZE = 28
        grid = np.random.uniform(0, 0.8, (SIZE, SIZE))
        grid[7:12, 9:16] = 0.3 + np.random.uniform(0, 0.5, (5, 7))
        grid[15:20, 15:22] = 0.25 + np.random.uniform(0, 0.45, (5, 7))
        fig_ndpi = go.Figure(go.Heatmap(
            z=grid, colorscale=[
                [0,    "#050D1A"],
                [0.18, "#0A2040"],
                [0.31, "#0A4030"],
                [0.50, "#0F6040"],
                [0.81, "#00BB88"],
                [1,    ACCENT],
            ],
            zmin=0, zmax=1,
            showscale=True,
            colorbar=dict(
                tickfont=dict(color="#6B8CAE", size=9),
                title=dict(text="NDPI", font=dict(color="#6B8CAE", size=10)),
            ),
        ))
        fig_ndpi.update_layout(**PLOTLY_LAYOUT, height=310)
        st.plotly_chart(fig_ndpi, use_container_width=True)
        st.markdown(
            f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:4px">'
            + "".join(
                f'<div style="display:flex;align-items:center;gap:4px">'
                f'<div style="width:10px;height:10px;background:{c};border-radius:2px"></div>'
                f'<span style="color:#4A6480;font-size:9px">{l}</span></div>'
                for c, l in [("#050D1A", "NDPI<0.1 Water"), ("#0A4030", "0.1–0.2"),
                             ("#00BB88", "0.2–0.5 Plastic"), (ACCENT, "NDPI>0.5 Dense")]
            ) + '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_arch:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("U-Net++ Architecture", "Multi-scale spectral segmentation")
        st.code("""INPUT  [B, 12, 512, 512]  ← 12 Sentinel-2 bands
    │
    ├─ Spectral Attention  ← band weighting σ(W·AvgPool)
    │
    ├─ ResNet-50 Encoder
    │   ├─ E1 [256, 128, 128]
    │   ├─ E2 [512, 64, 64]
    │   ├─ E3 [1024, 32, 32]
    │   └─ E4 [2048, 16, 16]
    │
    ├─ Dense Skip Connections (U-Net++)
    │   └─ X^{i,j} = H(cat(X^{i,k} k<j, Up(X^{i+1,j-1})))
    │
    ├─ Decoder  ← bilinear up + conv
    └─ HEAD [1, 512, 512] sigmoid

LOSS  α·L_focal + (1-α)·L_dice
      γ=2, α=0.75
IoU = 0.823   F1 = 0.881""", language="text")
        m1, m2 = st.columns(2)
        with m1:
            stat_card("Val IoU",   "0.823", color=ACCENT)
            st.markdown("<br>", unsafe_allow_html=True)
            stat_card("Precision", "0.904", color="#FFD166")
        with m2:
            stat_card("F1 Score",  "0.881", color=ACCENT3)
            st.markdown("<br>", unsafe_allow_html=True)
            stat_card("Recall",    "0.859", color=ACCENT2)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    section_header("Band Importance Analysis",
                   "Which Sentinel-2 bands drive plastic vs organic discrimination")
    band_imp = pd.DataFrame([
        {"band": "B2 Blue",   "importance": 0.12},
        {"band": "B3 Green",  "importance": 0.09},
        {"band": "B4 Red",    "importance": 0.14},
        {"band": "B8 NIR",    "importance": 0.28},
        {"band": "B8A",       "importance": 0.31},
        {"band": "B11 SWIR1", "importance": 0.82},
        {"band": "B12 SWIR2", "importance": 0.74},
    ])
    fig_imp = go.Figure(go.Bar(
        x=band_imp["band"], y=band_imp["importance"],
        marker=dict(color=ACCENT, line=dict(width=0)),
        hovertemplate="%{x}: %{y:.2f}<extra></extra>",
    ))
    fig_imp.update_layout(**PLOTLY_LAYOUT, height=200)
    st.plotly_chart(fig_imp, use_container_width=True)
    st.markdown(f'<span style="color:#4A6480;font-size:10px">SWIR bands (B11, B12) dominate — synthetic polymers exhibit characteristic SWIR reflectance unavailable to organic matter</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
#  TAB 3 — POLYMER ID
# ═══════════════════════════════════════════════
with tabs[2]:
    col_radar, col_lib = st.columns([1.2, 1])

    with col_radar:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Spectral Fingerprint Radar",
                       "7-band reflectance signatures — SAM classification")
        categories = SPECTRAL_RADAR["band"].tolist()
        fig_radar = go.Figure()
        for species, color in [("PET", ACCENT), ("HDPE", ACCENT3), ("PP", "#FFD166"), ("Algae", ACCENT2)]:
            vals = SPECTRAL_RADAR[species].tolist()
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=species,
                line=dict(color=color, width=2),
                fillcolor=color + "1A",
            ))
        fig_radar.update_layout(
            **PLOTLY_LAYOUT, height=320,
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="#0F2040",
                                tickfont=dict(color="#4A6480", size=8)),
                angularaxis=dict(gridcolor="#0F2040", tickfont=dict(color="#6B8CAE", size=9)),
                bgcolor="#070F1C",
            ),
            legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_lib:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("SWIR Absorption Bands", "Characteristic λ per polymer (nm)")
        polymer_bands = [
            ("PET",   [1714, 2165, 2505], ACCENT),
            ("HDPE",  [1728, 2310, 2350], ACCENT3),
            ("PP",    [1722, 2308, 2352], "#FFD166"),
            ("PS",    [1680, 2140, 2260], ACCENT2),
            ("Nylon", [1514, 1982, 2052], "#A78BFA"),
        ]
        for name, bands, color in polymer_bands:
            band_html = " ".join(
                f'<span style="background:#0A1520;color:{color}BB;'
                f'border:1px solid {color}33;border-radius:3px;'
                f'padding:1px 5px;font-size:10px;font-family:monospace">{b}</span>'
                for b in bands
            )
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">'
                f'{glow_badge(name, color)}'
                f'<div style="display:flex;gap:4px">{band_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("<br>", unsafe_allow_html=True)
        section_header("Class Imbalance Strategy")
        st.code("""# Training data handling:
# 1. Focal Loss: down-weight easy negatives
#    L_f = -(1-p_t)^γ log(p_t), γ=2
# 2. Per-class oversampling (ROS for Nylon)
# 3. Spectra augmentation: additive gaussian
#    noise σ=0.005 on all bands
# 4. Mixup: λ~Beta(α=0.2) spectral blending
# 5. Confusion penalty: weight matrix W_ij
#    penalises plastic→organic errors 3x""", language="python")
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
#  TAB 4 — BACKTRACKING
# ═══════════════════════════════════════════════
with tabs[3]:
    col_bt_map, col_bt_src = st.columns([1.4, 1])

    with col_bt_map:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Lagrangian Reverse-Tracking",
                       "Ensemble particle backtracking — Bay of Bengal", "N=500")
        # Reuse map with trajectory lines
        fig_bt = go.Figure()
        fig_bt.add_shape(type="rect", x0=80.1, x1=80.5, y0=12.8, y1=13.4,
                         fillcolor="#050D1A", line_color="#0F2040")
        # Particle trajectory
        traj_lats = [13.08 - i * 0.022 + math.sin(i * 0.5) * 0.04 for i in range(15)]
        traj_lons = [80.27 - i * 0.015 + math.cos(i * 0.4) * 0.03 for i in range(15)]
        for i in range(len(traj_lats) - 1):
            alpha = 1 - i / len(traj_lats)
            fig_bt.add_trace(go.Scatter(
                x=traj_lons[i:i+2], y=traj_lats[i:i+2], mode="lines",
                line=dict(color=ACCENT, width=2 * alpha, dash="dot"),
                showlegend=False, hoverinfo="skip",
            ))
        fig_bt.add_trace(go.Scatter(
            x=traj_lons, y=traj_lats, mode="markers",
            marker=dict(
                size=[10 if i == 0 else 5 for i in range(len(traj_lats))],
                color=[ACCENT if i == 0 else ACCENT2 for i in range(len(traj_lats))],
                opacity=[max(0.3, 1 - i * 0.06) for i in range(len(traj_lats))],
            ),
            name="Particle Trajectory",
        ))
        for s in BACKTRACK_SOURCES:
            fig_bt.add_trace(go.Scatter(
                x=[s["lon"]], y=[s["lat"]], mode="markers+text",
                marker=dict(size=s["prob"] * 45 + 8, color=ACCENT2, opacity=0.7),
                text=[s["name"].split()[0]], textposition="top right",
                textfont=dict(color=BRIGHT, size=9),
                name=s["name"],
                hovertemplate=f"{s['name']}<br>P={s['prob']*100:.1f}%<extra></extra>",
            ))
        fig_bt.update_layout(
            **PLOTLY_LAYOUT, height=300,
            xaxis=dict(range=[80.1, 80.5], gridcolor="#0F2040"),
            yaxis=dict(range=[12.8, 13.4], gridcolor="#0F2040"),
            legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_bt, use_container_width=True)
        st.code("""dx/dt = −u(x,t)   [reverse ocean current]
dy/dt = −v(x,t)
x(t+dt) = x(t) − u·dt + √(2D·dt)·ξ
D ≈ 100 m²/s  |  dt = 3600 s
Physics residual: |∂c/∂t + u·∇c − D∇²c| < 0.012""", language="text")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_bt_src:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Source Attribution", "Probability by discharge point")
        for i, s in enumerate(BACKTRACK_SOURCES):
            color = ACCENT2 if i == 0 else ACCENT3
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;margin-bottom:4px">'
                f'<span style="color:{BRIGHT};font-size:12px">{s["name"]}</span>'
                f'<span style="color:{ACCENT2};font-family:monospace;font-size:12px">'
                f'{s["prob"]*100:.1f}%</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(s["prob"])
            st.markdown(f'<span style="color:#4A6480;font-size:10px">{s["dist_km"]} km · {s["prob"]*100:.1f}% probable</span>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("PINN Surrogate Architecture",
                       "Physics-Informed NN — advection-diffusion")
        st.code("""NETWORK INPUT: [x, y, t]

ARCHITECTURE (MLP):
  8 hidden layers × 256 neurons
  Tanh activation (smooth derivatives)
  Fourier encoding: γ(x)=[sin(Bx),cos(Bx)]

OUTPUTS: [u, v, c, p]

LOSS:
  L = L_data + λ₁L_physics + λ₂L_BC
  L_physics = |∂c/∂t + u·∇c - D∇²c|²
  λ₁=0.1, λ₂=0.01""", language="text")
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
#  TAB 5 — DEGRADATION
# ═══════════════════════════════════════════════
with tabs[4]:
    col_deg, col_age = st.columns([1.4, 1])

    with col_deg:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("UV Oxidation Degradation Curves",
                       "CI(t) = CI_max · (1 − exp(−k_UV · t))", "k_UV=0.018/mo")
        fig_deg = go.Figure()
        for col_name, color, name, dash in [
            ("carbonyl",     ACCENT,  "Carbonyl Index CI(t)", "solid"),
            ("reflectance",  ACCENT3, "Reflectance Decay",    "solid"),
            ("fragmentation",ACCENT2, "Fragmentation Prob",   "dash"),
        ]:
            fig_deg.add_trace(go.Scatter(
                x=DEGRADATION_CURVE["month"],
                y=DEGRADATION_CURVE[col_name],
                mode="lines", name=name,
                line=dict(color=color, width=2, dash=dash),
            ))
        fig_deg.update_layout(
            **PLOTLY_LAYOUT, height=270,
            xaxis=dict(title=dict(text="Age (months)", font=dict(color="#4A6480", size=10)),
                       gridcolor="#0F2040"),
            legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_deg, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Age Estimation Model", "Multi-feature regression framework")
        st.code("""FEATURES:
  CI  = B11/B8A  ← Carbonyl Index proxy
  YI  = (B4-B2)/B3  ← Yellowness Index
  RI  = σ(spectral variance)  ← Roughness

MODEL: ĝ(t) = β₀ + β₁·CI + β₂·YI + β₃·RI
  + Random Forest residual corrector (n=200)

INVERSE UV MODEL:
  t = −ln(1 − CI/CI_max) / k_UV
  k_UV = {PET:0.018, HDPE:0.015, PP:0.020} /mo
  CI_max = 2.5

UNCERTAINTY: bootstrap CI, N=1000
  Mean MAE = 5.7 months | R² = 0.79""", language="text")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_age:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Age Distribution", "Detected fragments by estimated age")
        fig_age = go.Figure(go.Bar(
            x=AGE_DIST["range"], y=AGE_DIST["pct"],
            marker=dict(color=ACCENT3, line=dict(width=0)),
            hovertemplate="%{x}: %{y}%<extra></extra>",
        ))
        fig_age.update_layout(**PLOTLY_LAYOUT, height=190)
        st.plotly_chart(fig_age, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Degradation Stages")
        stages = [
            ("Fresh",               "0–3 mo",  "Glossy surface, intact polymer",       ACCENT),
            ("Early Weathering",    "3–12 mo", "Minor yellowing, micro-cracks",         ACCENT3),
            ("Moderate",            "1–3 yr",  "Chalking, embrittlement",               "#FFD166"),
            ("Advanced",            "3–6 yr",  "Fragmentation, heavy oxidation",        ACCENT2),
            ("Severely Degraded",   "6+ yr",   "Microplastic, pigment loss",            "#EF4444"),
        ]
        for label, range_val, desc, color in stages:
            st.markdown(
                f'<div style="display:flex;gap:10px;margin-bottom:10px;align-items:flex-start">'
                f'<div style="width:4px;min-width:4px;border-radius:2px;background:{color};min-height:32px"></div>'
                f'<div>'
                f'<span style="color:{color};font-size:11px;font-weight:700">{label}</span> '
                f'{glow_badge(range_val, color)}'
                f'<div style="color:#4A6480;font-size:10px;margin-top:2px">{desc}</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
#  TAB 6 — METRICS
# ═══════════════════════════════════════════════
with tabs[5]:
    m1, m2, m3, m4 = st.columns(4)
    with m1: stat_card("Segmentation IoU",    METRICS["segmentation_iou"],      sub="U-Net++ val set",       color=ACCENT)
    with m2: stat_card("Classification Acc",  METRICS["classification_accuracy"],sub="6-class polymer",       color=ACCENT3)
    with m3: stat_card("Source Error",        f'{METRICS["source_error_km"]} km',sub="Mean attribution dist", color=ACCENT2)
    with m4: stat_card("Age MAE",             f'{METRICS["age_mae_months"]} mo', sub="Degradation model",     color="#FFD166")

    st.markdown("<br>", unsafe_allow_html=True)

    col_perf, col_cm = st.columns(2)

    with col_perf:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Segmentation Performance", "Per-class IoU & F1 across polymer types")
        perf_data = pd.DataFrame([
            {"class": "PET",   "IoU": 0.862, "F1": 0.903},
            {"class": "HDPE",  "IoU": 0.831, "F1": 0.874},
            {"class": "PP",    "IoU": 0.817, "F1": 0.858},
            {"class": "PS",    "IoU": 0.784, "F1": 0.831},
            {"class": "Nylon", "IoU": 0.746, "F1": 0.801},
            {"class": "Algae", "IoU": 0.912, "F1": 0.941},
        ])
        fig_perf = go.Figure()
        fig_perf.add_trace(go.Bar(y=perf_data["class"], x=perf_data["IoU"],
                                  orientation="h", name="IoU", marker_color=ACCENT))
        fig_perf.add_trace(go.Bar(y=perf_data["class"], x=perf_data["F1"],
                                  orientation="h", name="F1",  marker_color=ACCENT3))
        fig_perf.update_layout(
            **PLOTLY_LAYOUT, height=240, barmode="group",
            xaxis=dict(range=[0, 1], gridcolor="#0F2040"),
            legend=dict(font=dict(color="#6B8CAE", size=9), bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_perf, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_cm:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Confusion Matrix (6-class)", "Polymer classification")
        classes = ["PET", "HDPE", "PP", "PS", "Nylon", "Algae"]
        cm = np.array([
            [0.86, 0.04, 0.03, 0.02, 0.01, 0.04],
            [0.03, 0.83, 0.06, 0.03, 0.02, 0.03],
            [0.04, 0.05, 0.82, 0.04, 0.03, 0.02],
            [0.02, 0.03, 0.05, 0.78, 0.05, 0.07],
            [0.01, 0.02, 0.03, 0.04, 0.75, 0.15],
            [0.01, 0.01, 0.01, 0.02, 0.04, 0.91],
        ])
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=classes, y=classes,
            colorscale=[[0, "#0A1520"], [0.5, ACCENT3 + "88"], [1, ACCENT]],
            text=np.round(cm * 100).astype(int),
            texttemplate="%{text}",
            textfont=dict(color=BRIGHT, size=10),
            showscale=False,
        ))
        fig_cm.update_layout(**PLOTLY_LAYOUT, height=240,
                             xaxis=dict(title="Predicted", gridcolor="#0F2040"),
                             yaxis=dict(title="Actual",    gridcolor="#0F2040", autorange="reversed"))
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    section_header("System Evaluation Summary", "Plastic Ledger v1.0 — full pipeline metrics")
    ev_cols = st.columns(3)
    eval_metrics = [
        ("Segmentation IoU (val)",                 "0.823",   ">0.75 ✓",      ACCENT),
        ("Classification Accuracy",                 "89.1%",   ">85% ✓",       ACCENT3),
        ("Source Attribution Error",                "14.2 km", "<20 km ✓",     ACCENT2),
        ("Age MAE",                                 "5.7 mo",  "<8 months ✓",  "#FFD166"),
        ("Physics Residual |∂c/∂t+u·∇c-D∇²c|",    "0.0083",  "<0.015 ✓",     "#A78BFA"),
        ("Processing Time / Scene",                 "2.4 min", "<5 min ✓",     "#64748b"),
    ]
    for i, (label, value, target, color) in enumerate(eval_metrics):
        with ev_cols[i % 3]:
            st.markdown(
                f'<div style="background:#070F1C;border-radius:6px;padding:12px;margin-bottom:10px">'
                f'<div style="color:#4A6480;font-size:10px;margin-bottom:4px">{label}</div>'
                f'<div style="color:{color};font-size:18px;font-family:Space Mono,monospace;font-weight:700">{value}</div>'
                f'<div style="color:#2A4A3A;font-size:10px;margin-top:2px">Target: {target}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
#  TAB 7 — PIPELINE
# ═══════════════════════════════════════════════
with tabs[6]:
    col_pipe, col_arch = st.columns([1.2, 1])

    with col_pipe:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("End-to-End Pipeline", "Full forensic processing chain")

        # Pipeline state in session
        if "pipeline_done" not in st.session_state:
            st.session_state.pipeline_done = False

        run_btn = st.button("▶  RUN FULL PIPELINE", use_container_width=True,
                            type="primary")

        pipeline_stages = [
            ("📡", "Data Ingestion",       "Sentinel-2 + ERA5 + HYCOM"),
            ("🌫",  "ATM Correction",       "DOS / Py6S correction, band norm"),
            ("📊", "NDPI Computation",     "(SWIR1−NIR)/(SWIR1+NIR)"),
            ("🧠", "U-Net++ Segmentation", "12-band → binary mask, IoU=0.82"),
            ("🔬", "Polymer Classification","SAM + Transformer, 6 classes"),
            ("🌊", "Lagrangian Backtrack", "N=500 particles, 30-day window"),
            ("⏱",  "Degradation Estimate", "CI model, age regression"),
            ("📋", "Report Generation",    "Source attribution + confidence"),
        ]

        # Always-on stages (first 3 are pre-complete)
        progress_bar = st.empty()
        stage_placeholder = st.empty()

        if run_btn:
            import time
            st.session_state.pipeline_done = False
            prog = progress_bar.progress(0)
            for idx, (icon, stage, detail) in enumerate(pipeline_stages):
                pct = int((idx + 1) / len(pipeline_stages) * 100)
                prog.progress(pct)
                stage_placeholder.markdown(
                    f'<span style="color:{ACCENT};font-size:11px;font-family:monospace">'
                    f'▶ {stage} ... {pct}%</span>',
                    unsafe_allow_html=True,
                )
                time.sleep(0.6)
            st.session_state.pipeline_done = True
            stage_placeholder.markdown(
                f'<div style="background:{ACCENT}11;border:1px solid {ACCENT}44;'
                f'border-radius:6px;padding:10px;margin-top:8px">'
                f'<div style="color:{ACCENT};font-size:12px;margin-bottom:4px">✓ PIPELINE COMPLETE</div>'
                f'<div style="color:#6B8CAE;font-size:11px">7 clusters detected · PET dominant · Cooum River primary source</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Stage checklist
        for i, (icon, stage, detail) in enumerate(pipeline_stages):
            done = st.session_state.pipeline_done or i < 3
            bg    = f"{ACCENT}08" if done else "#070F1C"
            border= f"{ACCENT}33" if done else "#0F2040"
            text_color = BRIGHT if done else "#4A6480"
            check = "✓" if done else str(i + 1)
            check_bg = ACCENT if done else "#0A1520"
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:12px;padding:10px 12px;'
                f'margin-bottom:4px;background:{bg};border:1px solid {border};border-radius:6px">'
                f'<span style="font-size:16px">{icon}</span>'
                f'<div style="flex:1">'
                f'<div style="color:{text_color};font-size:12px">{stage}</div>'
                f'<div style="color:#2A4060;font-size:10px">{detail}</div>'
                f'</div>'
                f'<div style="width:18px;height:18px;border-radius:50%;background:{check_bg};'
                f'border:1px solid {ACCENT if done else "#1A3050"};display:flex;'
                f'align-items:center;justify-content:center;font-size:9px;color:#000;'
                f'font-family:monospace">{check}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_arch:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("System Architecture", "Module integration diagram")
        st.code("""┌─────────────────────────────────────┐
│  SATELLITE DATA LAYER               │
│  Sentinel-2 · ERA5 · HYCOM · CMEMS  │
└──────────────┬──────────────────────┘
               │ Rasterio / SentinelHub
┌──────────────▼──────────────────────┐
│  PREPROCESSING                       │
│  ATM Correction → Band Stack → NDPI  │
└──────────────┬──────────────────────┘
               │ 12-band tensor [B,12,H,W]
┌──────────────▼──────────────────────┐
│  SEGMENTATION MODULE                 │
│  U-Net++ + SpectralAttention         │
│  Output: binary mask + confidence    │
└──────┬────────────────────────────── ┘
       │ cluster polygons
┌──────▼─────────────────────────────── ┐
│  CLASSIFICATION MODULE                 │
│  SAM + Spectral-CNN → polymer type     │
└──────┬─────────────────────────────────┘
       │ {cluster, polymer, spectral_vec}
┌──────▼─────────┐  ┌───────────────────┐
│  BACKTRACKING  │  │  DEGRADATION      │
│  Lagrangian    │  │  UV Model + Regr. │
│  PINN-surrogate│  │  Age + Stage      │
└──────┬─────────┘  └────────┬──────────┘
       └───────────┬──────────┘
┌──────────────────▼────────────────────┐
│  REPORT ENGINE                         │
│  Source attribution + confidence map   │
│  FastAPI JSON → Dashboard              │
└────────────────────────────────────────┘""", language="text")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        section_header("Compute Requirements")
        compute = [
            ("GPU",               "A100 40GB (train) / T4 (infer)"),
            ("Inference / Scene", "~2.4 min (T4 GPU)"),
            ("Training Data",     "~50k labeled patches"),
            ("Model Size",        "U-Net++ ~87M params"),
            ("Batch Size",        "16 (512×512 patches)"),
            ("Satellite Latency", "~5 days (Sentinel-2)"),
        ]
        for k, v in compute:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:5px 0;border-bottom:1px solid #0F1E30">'
                f'<span style="color:#4A6480;font-size:11px">{k}</span>'
                f'<span style="color:{BRIGHT};font-size:11px;font-family:monospace">{v}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown(f"""
<div style="border-top:1px solid {ACCENT}11;padding:12px 0;
            display:flex;justify-content:space-between;margin-top:24px">
  <span style="color:#2A4060;font-size:10px;font-family:monospace">
    PLASTIC LEDGER v1.0 · Environmental Forensic AI · Bay of Bengal
  </span>
  <span style="color:#2A4060;font-size:10px;font-family:monospace">
    Sentinel-2 MSI · NDPI · U-Net++ · Lagrangian RT · UV Degradation
  </span>
</div>
""", unsafe_allow_html=True)
