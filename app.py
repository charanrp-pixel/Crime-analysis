"""
╔══════════════════════════════════════════════════════════════════╗
║         Crime Data Analysis & Pattern Detection                  ║
║         Built with Streamlit · Pandas · Seaborn · Folium        ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import subprocess
import sys

# ── auto-generate dataset if absent ─────────────────────────────────────────
if not os.path.exists("data/crime_data.csv"):
    subprocess.run([sys.executable, "generate_data.py"], check=True)

import kaggle

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import folium
from folium.plugins import HeatMap, MarkerCluster
import streamlit as st
from streamlit_folium import st_folium

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crime Data Analysis & Pattern Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;700;900&family=Share+Tech+Mono&display=swap');

  html, body, [class*="css"] { 
      font-family: 'Share Tech Mono', monospace; 
  }

  /* Deep tactical background with grid effect */
  .stApp {
    background-color: #030712;
    background-image: 
      linear-gradient(rgba(0, 240, 255, 0.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0, 240, 255, 0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    color: #e2e8f0;
  }

  /* Sidebar styling - Command Center feel */
  [data-testid="stSidebar"] {
    background: #020617;
    border-right: 2px solid rgba(0, 240, 255, 0.3);
    box-shadow: 4px 0 15px rgba(0, 240, 255, 0.05);
  }
  [data-testid="stSidebar"] * { 
      font-family: 'Share Tech Mono', monospace !important;
      color: #94a3b8 !important; 
  }
  [data-testid="stSidebar"] h4 {
      color: #00F0FF !important;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      border-bottom: 1px solid rgba(0, 240, 255, 0.2);
      padding-bottom: 5px;
  }

  /* Metric cards - HUD Style */
  [data-testid="metric-container"] {
    background: rgba(2, 6, 23, 0.7);
    border: 1px solid rgba(0, 240, 255, 0.4);
    border-left: 4px solid #00F0FF;
    border-radius: 4px;
    padding: 15px 20px;
    box-shadow: 0 0 15px rgba(0, 240, 255, 0.1) inset;
    backdrop-filter: blur(4px);
    transition: all 0.3s ease;
  }
  [data-testid="metric-container"]:hover { 
      border-left-color: #39FF14;
      box-shadow: 0 0 20px rgba(57, 255, 20, 0.2) inset;
  }
  [data-testid="stMetricValue"] { 
      color: #39FF14 !important; 
      font-family: 'Orbitron', sans-serif !important; 
      font-weight: 700; 
      font-size: 2.2rem; 
      text-shadow: 0 0 10px rgba(57, 255, 20, 0.3);
  }
  [data-testid="stMetricLabel"] { 
      color: #00F0FF !important; 
      font-size: 0.9rem; 
      text-transform: uppercase;
      letter-spacing: 1px;
  }

  /* Section headers - Tactical brackets */
  .section-header {
    background: rgba(0, 240, 255, 0.05);
    border: 1px solid rgba(0, 240, 255, 0.2);
    border-left: 4px solid #00F0FF;
    padding: 8px 15px;
    margin: 24px 0 16px 0;
    font-size: 1.1rem;
    font-weight: 700;
    color: #00F0FF;
    text-transform: uppercase;
    letter-spacing: 2px;
  }
  .section-header::after {
      content: " // SYS.OK";
      float: right;
      color: #39FF14;
      font-size: 0.8rem;
      margin-top: 4px;
  }

  /* Hero banner - Intelligence Console */
  .hero-banner {
    background: #020617;
    border: 1px solid rgba(0, 240, 255, 0.3);
    border-left: 5px solid #FF003C;
    border-radius: 4px;
    padding: 25px 35px;
    margin-bottom: 25px;
    box-shadow: 0 0 25px rgba(255, 0, 60, 0.1);
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
      content: "";
      position: absolute;
      top: 0; left: 0; right: 0; height: 1px;
      background: linear-gradient(90deg, transparent, #FF003C, transparent);
  }
  .hero-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 2.2rem;
    font-weight: 900;
    color: #FFFFFF;
    text-shadow: 0 0 10px rgba(255, 255, 255, 0.2);
    letter-spacing: 2px;
    margin: 0 0 8px 0;
    text-transform: uppercase;
  }
  .hero-subtitle {
    color: #00F0FF;
    font-size: 0.95rem;
    text-transform: uppercase;
    letter-spacing: 3px;
    font-weight: 600;
  }

  /* Chart container */
  .chart-box {
    background: #020617;
    border: 1px solid rgba(0, 240, 255, 0.15);
    padding: 15px;
    margin-top: 12px;
    position: relative;
  }
  /* Corner accents for charts */
  .chart-box::before {
      content: ''; position: absolute; top: -1px; left: -1px;
      width: 15px; height: 15px; border-top: 2px solid #00F0FF; border-left: 2px solid #00F0FF;
  }
  .chart-box::after {
      content: ''; position: absolute; bottom: -1px; right: -1px;
      width: 15px; height: 15px; border-bottom: 2px solid #00F0FF; border-right: 2px solid #00F0FF;
  }

  /* Tabs - Tactical */
  .stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: transparent;
    border-bottom: 1px solid rgba(0, 240, 255, 0.2);
  }
  .stTabs [data-baseweb="tab"] {
    background: #020617;
    border: 1px solid rgba(0, 240, 255, 0.2) !important;
    border-bottom: none !important;
    color: #64748b;
    padding: 8px 16px;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-size: 0.85rem;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(0, 240, 255, 0.1) !important;
    color: #00F0FF !important;
    border-top: 2px solid #00F0FF !important;
    box-shadow: 0 -5px 10px rgba(0, 240, 255, 0.1) !important;
  }

  /* Select and inputs */
  .stSelectbox > div > div, .stTextInput > div > div {
    background: rgba(0, 0, 0, 0.4);
    border: 1px solid rgba(0, 240, 255, 0.3);
    color: #00F0FF;
    border-radius: 2px;
    font-family: 'Share Tech Mono', monospace;
  }
  
  /* Buttons */
  .stButton > button {
      background: rgba(0, 240, 255, 0.1);
      border: 1px solid #00F0FF;
      color: #00F0FF;
      text-transform: uppercase;
      letter-spacing: 1px;
      font-weight: 700;
      border-radius: 2px;
      transition: all 0.2s;
  }
  .stButton > button:hover {
      background: #00F0FF;
      color: #000;
      box-shadow: 0 0 15px rgba(0, 240, 255, 0.5);
  }

  /* Tables */
  [data-testid="stDataFrame"] {
      border: 1px solid rgba(0, 240, 255, 0.3) !important;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #020617; }
  ::-webkit-scrollbar-thumb { background: rgba(0, 240, 255, 0.3); }
  ::-webkit-scrollbar-thumb:hover { background: #00F0FF; }

  /* Footer */
  .footer {
    text-align: center;
    color: #475569;
    font-size: 0.75rem;
    padding: 24px 0 8px 0;
    border-top: 1px solid rgba(0, 240, 255, 0.1);
    margin-top: 40px;
    text-transform: uppercase;
    letter-spacing: 2px;
  }
</style>
""", unsafe_allow_html=True)

# ── Colour palette ────────────────────────────────────────────────────────────
CRIME_COLORS = {
    "Cybercrime": "#00F0FF",   # neon cyan
    "Robbery":    "#FFB000",   # amber
    "Kidnap":     "#B829EA",   # bright purple
    "Assault":    "#FF3366",   # hot pink/red
    "Murder":     "#FF003C",   # deep crimson
}
PALETTE = list(CRIME_COLORS.values())

SEVERITY_COLORS = {
    "Low":      "#00F0FF",   # cyan
    "Medium":   "#39FF14",   # neon green
    "High":     "#FFB000",   # tactical amber
    "Critical": "#FF003C",   # crimson alert
}

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/crime_data.csv")
    month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    df["Month"] = pd.Categorical(df["Month"], categories=month_order, ordered=True)
    return df

if "kaggle_adapted_df" not in st.session_state:
    df = load_data()
else:
    df = st.session_state["kaggle_adapted_df"]

# ── Matplotlib / Seaborn theme ────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette=PALETTE)
plt.rcParams.update({
    "figure.facecolor":  "#020617",
    "axes.facecolor":    "#00f0ff05",
    "axes.edgecolor":    "#00f0ff4c",
    "axes.labelcolor":   "#FFFFFF",
    "axes.titlecolor":   "#FFFFFF",
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "axes.grid":         True,
    "grid.color":        "#00f0ff1a",
    "grid.linewidth":    1,
    "grid.linestyle":    "--",
    "xtick.color":       "#FFFFFF",
    "ytick.color":       "#FFFFFF",
    "text.color":        "#e2e8f0",
    "legend.facecolor":  "#020617",
    "legend.edgecolor":  "#00f0ff4c",
    "legend.labelcolor": "#e2e8f0",
    "font.family":       "monospace",
})

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
      <div style='font-family: Orbitron; font-weight:900; font-size:1.6rem; color:#FFFFFF; text-shadow: 0 0 10px rgba(0, 240, 255, 0.5);'>C.A.N.</div>
      <div style='font-weight:700; font-size:0.8rem; color:#00F0FF; letter-spacing: 2px;'>CRIME ANALYSIS NETWORK</div>
      <div style='font-size:0.65rem; color:#FF003C; margin-top:4px; letter-spacing: 1px;'>RESTRICTED ACCESS // DEPT. OF CYBER SECURITY</div>
    </div>
    <hr style='border-color:rgba(0, 240, 255, 0.2); margin: 12px 0;'>
    """, unsafe_allow_html=True)

    # ── Kaggle Integration ──────────────────────────────────────────────────────
    st.markdown("#### 💾 Data Source")
    data_source_opt = st.radio("Choose Dataset", ["🏠 Built-in Synthetic", "📥 Load Kaggle Dataset"], index=0, horizontal=False)
    
    if data_source_opt == "📥 Load Kaggle Dataset":
        st.markdown("<div style='background:#1e3a5f; padding:10px; border-radius:10px; margin-bottom:15px; font-size:0.85rem;'>Enter a Kaggle dataset slug (e.g. <code>chicago/chicago-crime</code>).</div>", unsafe_allow_html=True)
        kaggle_slug = st.text_input("Kaggle Dataset Slug", placeholder="username/dataset-name")
        if st.button("⬇️ Download Kaggle Data"):
            with st.spinner("Downloading and auto-processing..."):
                try:
                    kaggle.api.dataset_download_files(kaggle_slug, path="data/kaggle", unzip=True)
                    csvs = [f for f in os.listdir("data/kaggle") if f.endswith(".csv")]
                    if csvs:
                        csvs.sort(key=lambda x: os.path.getsize(os.path.join("data/kaggle", x)), reverse=True)
                        csv_path = os.path.join("data/kaggle", csvs[0])
                        st.session_state["kaggle_csv_path"] = csv_path
                        
                        # --- AUTO MAP DATA ---
                        full_k_df = pd.read_csv(csv_path, nrows=5000, on_bad_lines="skip", low_memory=False)
                        cols_lower = [str(c).lower() for c in full_k_df.columns]
                        
                        # Guess Crime Type
                        c_type = full_k_df.columns[0]
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if any(x in c_l for x in ['primary type', 'crm cd desc', 'ofns_desc', 'offense', 'crime', 'description', 'type', 'category', 'group']):
                                c_type = c
                                break
                                
                        # Guess City
                        c_city = None
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if any(x in c_l for x in ['city', 'boro', 'area', 'district', 'region', 'state', 'location']):
                                c_city = c
                                break
                                
                        # Guess Lat
                        c_lat = None
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if 'lat' in c_l or 'y_coor' in c_l or c_l == 'y':
                                c_lat = c
                                break
                                
                        # Guess Lon
                        c_lon = None
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if 'lon' in c_l or 'lng' in c_l or 'x_coor' in c_l or c_l == 'x':
                                c_lon = c
                                break

                        adapted_df = pd.DataFrame()
                        adapted_df["Crime_Type"] = full_k_df[c_type].fillna("Unknown").astype(str)
                        
                        if c_city:
                            adapted_df["City"] = full_k_df[c_city].astype(str).fillna("Unknown")
                        else:
                            adapted_df["City"] = "Unknown"
                            
                        if c_lat and c_lon:
                            adapted_df["Latitude"] = pd.to_numeric(full_k_df[c_lat], errors="coerce").fillna(20.5937)
                            adapted_df["Longitude"] = pd.to_numeric(full_k_df[c_lon], errors="coerce").fillna(78.9629)
                        else:
                            adapted_df["Latitude"] = 20.5937 + np.random.normal(0, 1, len(adapted_df))
                            adapted_df["Longitude"] = 78.9629 + np.random.normal(0, 1, len(adapted_df))
                            
                        # Try to map actual Year
                        c_year = None
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if 'year' in c_l:
                                c_year = c
                                break
                        
                        if c_year:
                            adapted_df["Year"] = full_k_df[c_year].fillna(2024).astype(int)
                        else:
                            adapted_df["Year"] = 2024
                            
                        # Try to map actual Cases
                        c_cases = None
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if any(x in c_l for x in ['cases_reported', 'total', 'count', 'cases', 'incidents']):
                                c_cases = c
                                break
                                
                        if c_cases:
                            adapted_df["Monthly_Cases"] = pd.to_numeric(full_k_df[c_cases], errors="coerce").fillna(1)
                        else:
                            adapted_df["Monthly_Cases"] = 1
                            
                        # Try to map Arrested / Convicted
                        c_arrested = None
                        for c, c_l in zip(full_k_df.columns, cols_lower):
                            if any(x in c_l for x in ['arrest', 'convict', 'charge']):
                                c_arrested = c
                                break
                                
                        if c_arrested:
                            adapted_df["Arrested"] = pd.to_numeric(full_k_df[c_arrested], errors="coerce").fillna(0)
                        else:
                            adapted_df["Arrested"] = 0
                            
                        # Simulate missing Fields smoothly
                        adapted_df["Month"] = "Jan"
                        month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
                        adapted_df["Month"] = pd.Categorical(adapted_df["Month"], categories=month_order, ordered=True)
                        adapted_df["Severity"] = np.random.choice(["Low", "Medium", "High", "Critical"], len(adapted_df))
                        adapted_df["Financial_Loss"] = np.random.randint(0, 50000, len(adapted_df))
                        adapted_df["Solved"] = "No"
                        
                        st.session_state["kaggle_adapted_df"] = adapted_df
                        st.success(f"Successfully auto-mapped dataset: {csvs[0]}")
                        st.rerun()
                    else:
                        st.error("No CSV found in the downloaded dataset.")
                except Exception as e:
                    st.error(f"Download Error: {e}")
                
        if st.button("♻️ Reset to Formatted Synthetic Data"):
            if "kaggle_adapted_df" in st.session_state:
                del st.session_state["kaggle_adapted_df"]
                st.rerun()

    st.markdown("#### 🎯 Filter Controls")

    selected_crime = st.selectbox(
        "Select Crime Type",
        ["All Crimes"] + sorted(df["Crime_Type"].unique().tolist()),
        index=0,
    )

    selected_city = st.selectbox(
        "Select City",
        ["All Cities"] + sorted(df["City"].unique().tolist()),
        index=0,
    )

    selected_years = st.multiselect(
        "Select Year(s)",
        sorted(df["Year"].unique().tolist()),
        default=sorted(df["Year"].unique().tolist()),
    )

    st.markdown("<hr style='border-color:#1e3a5f; margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown("#### 📊 Visualization Type")

    chart_type = st.radio(
        "Choose Chart",
        ["Bar Graph", "Box Plot", "Line Chart", "Histogram", "Scatter Plot"],
        index=0,
    )

    st.markdown("<hr style='border-color:#1e3a5f; margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown("#### 🗺️ Hotspot Settings")
    hotspot_crime = st.selectbox(
        "Crime for Hotspot Map",
        sorted(df["Crime_Type"].unique().tolist()),
        index=0,
    )
    map_style = st.radio("Map Style", ["Heatmap", "Cluster Pins"], index=0)

    st.markdown("<hr style='border-color:#1e3a5f; margin:16px 0;'>", unsafe_allow_html=True)
    st.caption("📂 Data: Synthetic · Inspired by Kaggle Crime Datasets")
    st.caption("🧪 Records: 1,125 across 15 Indian Cities")

# ── Apply filters ─────────────────────────────────────────────────────────────
filtered = df.copy()
if selected_crime != "All Crimes":
    filtered = filtered[filtered["Crime_Type"] == selected_crime]
if selected_city != "All Cities":
    filtered = filtered[filtered["City"] == selected_city]
if selected_years:
    filtered = filtered[filtered["Year"].isin(selected_years)]

# ═══════════════════════════════════════════════════════════════════════════════
#  HERO BANNER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class='hero-banner'>
  <div class='hero-title'>📡 CRIME DATA ANALYSIS AND PATTERN DETECTION</div>
  <div class='hero-subtitle'>
    // CRIME SPREAD ANALYSIS · REAL-TIME HOTSPOT DETECTION · NETWORK VULNERABILITY AUDIT
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  KPI METRICS ROW
# ═══════════════════════════════════════════════════════════════════════════════
total_cases    = int(filtered["Monthly_Cases"].sum())
total_arrested = int(filtered["Arrested"].sum())
arrest_rate    = (total_arrested / total_cases * 100) if total_cases > 0 else 0
total_loss     = int(filtered["Financial_Loss"].sum())
n_cities       = filtered["City"].nunique()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📋 Total Cases",       f"{total_cases:,}")
c2.metric("🚔 Total Arrested",    f"{total_arrested:,}")
c3.metric("✅ Arrest Rate",       f"{arrest_rate:.1f}%")
c4.metric("💸 Financial Loss",    f"₹{total_loss:,.0f}")
c5.metric("🏙️ Cities Covered",   f"{n_cities}")

st.markdown("")

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_viz, tab_hotspot, tab_table = st.tabs([
    "📈  Visualizations",
    "🗺️  Hotspot Map",
    "📋  Data Table",
])

# ─── helper: styled fig ──────────────────────────────────────────────────────
def new_fig(w=12, h=6):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")
    return fig, ax

def render_chart(fig):
    for ax in fig.axes:
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    st.markdown("<div class='chart-box'>", unsafe_allow_html=True)
    st.pyplot(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    plt.close(fig)

# ══════════════════════════════════════════════════════════════════
#  TAB 1 — VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════
with tab_viz:
    st.markdown(f"<div class='section-header'>📊 {chart_type} · "
                f"{selected_crime} · {selected_city} · {', '.join(map(str, selected_years))}</div>",
                unsafe_allow_html=True)

    if filtered.empty:
        st.warning("⚠️ No data matches your filters. Adjust the sidebar selections.")
    else:
        # ── aggregate per crime type for most charts ──────────────────────
        crime_agg = (
            filtered.groupby("Crime_Type")["Monthly_Cases"]
            .sum()
            .reset_index()
            .sort_values("Monthly_Cases", ascending=False)
        )
        crime_colors = [CRIME_COLORS.get(c, "#60a5fa") for c in crime_agg["Crime_Type"]]

        # ── BAR GRAPH ─────────────────────────────────────────────────────
        if chart_type == "Bar Graph":
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Total Cases by Crime Type**")
                fig, ax = new_fig(7, 5)
                bars = ax.bar(
                    crime_agg["Crime_Type"], crime_agg["Monthly_Cases"],
                    color=crime_colors, edgecolor="#1e3a5f", linewidth=0.8,
                    width=0.55, zorder=3,
                )
                for bar, val in zip(bars, crime_agg["Monthly_Cases"]):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + crime_agg["Monthly_Cases"].max() * 0.01,
                        f"{val:,}", ha="center", va="bottom",
                        fontsize=9, color="#e2e8f0",
                    )
                ax.set_xlabel("Crime Type")
                ax.set_ylabel("Total Cases")
                ax.set_title("Crime Type Distribution")
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
                fig.tight_layout()
                render_chart(fig)

            with col_b:
                st.markdown("**Cases by City (Top 10)**")
                city_agg = (
                    filtered.groupby("City")["Monthly_Cases"]
                    .sum()
                    .nlargest(10)
                    .reset_index()
                )
                fig, ax = new_fig(7, 5)
                ax.barh(
                    city_agg["City"], city_agg["Monthly_Cases"],
                    color="#3b82f6", edgecolor="#1e3a5f", linewidth=0.8, zorder=3,
                )
                ax.set_xlabel("Total Cases")
                ax.set_title("Top 10 Cities by Crime Count")
                ax.invert_yaxis()
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
                fig.tight_layout()
                render_chart(fig)

            # Severity bar
            st.markdown("**Severity Distribution by Crime**")
            sev_agg = (
                filtered.groupby(["Crime_Type", "Severity"])["Monthly_Cases"]
                .sum()
                .reset_index()
            )
            fig, ax = new_fig(12, 5)
            sev_order = ["Low", "Medium", "High", "Critical"]
            sev_palette = [SEVERITY_COLORS[s] for s in sev_order]
            pivoted = sev_agg.pivot(index="Crime_Type", columns="Severity", values="Monthly_Cases").fillna(0)
            pivoted = pivoted.reindex(columns=[s for s in sev_order if s in pivoted.columns])
            pivoted.plot(
                kind="bar", ax=ax, color=sev_palette[:len(pivoted.columns)],
                edgecolor="#1e3a5f", linewidth=0.6, width=0.6,
            )
            ax.set_xlabel("Crime Type")
            ax.set_ylabel("Total Cases")
            ax.set_title("Severity Distribution Across Crime Types")
            ax.legend(title="Severity", loc="upper right")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            fig.tight_layout()
            render_chart(fig)

        # ── BOX PLOT ─────────────────────────────────────────────────────
        elif chart_type == "Box Plot":
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Monthly Cases Distribution by Crime**")
                fig, ax = new_fig(7, 5)
                order = sorted(filtered["Crime_Type"].unique())
                bp_colors = [CRIME_COLORS.get(c, "#60a5fa") for c in order]
                sns.boxplot(
                    data=filtered, x="Crime_Type", y="Monthly_Cases",
                    order=order, palette=bp_colors, ax=ax,
                    linewidth=1.2, flierprops=dict(marker="o", markerfacecolor="#f87171",
                                                    markersize=4, linestyle="none"),
                )
                ax.set_xlabel("Crime Type")
                ax.set_ylabel("Monthly Cases")
                ax.set_title("Case Spread — Box Plot")
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
                fig.tight_layout()
                render_chart(fig)

            with col_b:
                st.markdown("**Financial Loss Distribution by Crime**")
                fig, ax = new_fig(7, 5)
                sns.boxplot(
                    data=filtered, x="Crime_Type", y="Financial_Loss",
                    order=order, palette=bp_colors, ax=ax,
                    linewidth=1.2, flierprops=dict(marker="o", markerfacecolor="#fbbf24",
                                                    markersize=4, linestyle="none"),
                )
                ax.set_xlabel("Crime Type")
                ax.set_ylabel("Financial Loss (₹)")
                ax.set_title("Financial Loss Spread — Box Plot")
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x/1000)}K"))
                fig.tight_layout()
                render_chart(fig)

            # Arrest box
            st.markdown("**Arrests Distribution by Severity**")
            fig, ax = new_fig(12, 5)
            sev_order = ["Low", "Medium", "High", "Critical"]
            sev_pal = [SEVERITY_COLORS[s] for s in sev_order if s in filtered["Severity"].unique()]
            sns.boxplot(
                data=filtered, x="Severity", y="Arrested",
                order=[s for s in sev_order if s in filtered["Severity"].unique()],
                palette=sev_pal, ax=ax, linewidth=1.2,
            )
            ax.set_title("Arrests Distribution by Severity Level")
            ax.set_ylabel("Number Arrested")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            fig.tight_layout()
            render_chart(fig)

        # ── LINE CHART ────────────────────────────────────────────────────
        elif chart_type == "Line Chart":
            st.markdown("**Monthly Crime Trend by Crime Type**")
            month_crime = (
                filtered.groupby(["Month", "Crime_Type"])["Monthly_Cases"]
                .sum()
                .reset_index()
            )
            fig, ax = new_fig(12, 5)
            for crime, grp in month_crime.groupby("Crime_Type"):
                grp_sorted = grp.sort_values("Month")
                ax.plot(
                    grp_sorted["Month"].astype(str),
                    grp_sorted["Monthly_Cases"],
                    marker="o", linewidth=2.5, markersize=6,
                    label=crime, color=CRIME_COLORS.get(crime, "#60a5fa"),
                )
                ax.fill_between(
                    grp_sorted["Month"].astype(str),
                    grp_sorted["Monthly_Cases"],
                    alpha=0.08, color=CRIME_COLORS.get(crime, "#60a5fa"),
                )
            ax.set_xlabel("Month")
            ax.set_ylabel("Total Cases")
            ax.set_title("Crime Trend Over the Year")
            ax.legend(loc="upper right", framealpha=0.8)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            plt.xticks(rotation=30, ha="right")
            fig.tight_layout()
            render_chart(fig)

            # Year-over-year
            st.markdown("**Year-over-Year Total Cases**")
            year_crime = (
                filtered.groupby(["Year", "Crime_Type"])["Monthly_Cases"]
                .sum()
                .reset_index()
            )
            fig, ax = new_fig(12, 5)
            for crime, grp in year_crime.groupby("Crime_Type"):
                ax.plot(
                    grp["Year"].astype(str), grp["Monthly_Cases"],
                    marker="s", linewidth=2.5, markersize=8,
                    label=crime, color=CRIME_COLORS.get(crime, "#60a5fa"),
                )
            ax.set_xlabel("Year")
            ax.set_ylabel("Total Cases")
            ax.set_title("Year-over-Year Crime Comparison")
            ax.legend(loc="upper right")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            fig.tight_layout()
            render_chart(fig)

        # ── HISTOGRAM ─────────────────────────────────────────────────────
        elif chart_type == "Histogram":
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Distribution of Monthly Cases**")
                fig, ax = new_fig(7, 5)
                for crime in sorted(filtered["Crime_Type"].unique()):
                    subset = filtered[filtered["Crime_Type"] == crime]["Monthly_Cases"]
                    ax.hist(
                        subset, bins=20, alpha=0.65, label=crime,
                        color=CRIME_COLORS.get(crime, "#60a5fa"), edgecolor="#0f172a",
                    )
                ax.set_xlabel("Monthly Cases")
                ax.set_ylabel("Frequency")
                ax.set_title("Monthly Cases — Frequency Histogram")
                ax.legend(framealpha=0.8)
                fig.tight_layout()
                render_chart(fig)

            with col_b:
                st.markdown("**Financial Loss Distribution**")
                fig, ax = new_fig(7, 5)
                ax.hist(
                    filtered["Financial_Loss"].replace(0, np.nan).dropna(),
                    bins=25, color="#818cf8", edgecolor="#0f172a", alpha=0.85,
                )
                ax.set_xlabel("Financial Loss (₹)")
                ax.set_ylabel("Frequency")
                ax.set_title("Financial Loss Frequency")
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x/1000)}K"))
                fig.tight_layout()
                render_chart(fig)

            # Arrested histogram
            st.markdown("**Arrests — Histogram per Crime**")
            fig, ax = new_fig(12, 5)
            for crime in sorted(filtered["Crime_Type"].unique()):
                subset = filtered[filtered["Crime_Type"] == crime]["Arrested"]
                ax.hist(
                    subset, bins=20, alpha=0.65, label=crime,
                    color=CRIME_COLORS.get(crime, "#60a5fa"), edgecolor="#0f172a",
                )
            ax.set_xlabel("Arrested Count")
            ax.set_ylabel("Frequency")
            ax.set_title("Arrest Counts — Frequency Histogram")
            ax.legend()
            fig.tight_layout()
            render_chart(fig)

        # ── SCATTER PLOT ──────────────────────────────────────────────────
        elif chart_type == "Scatter Plot":
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Cases vs Financial Loss**")
                fig, ax = new_fig(7, 5)
                for crime in sorted(filtered["Crime_Type"].unique()):
                    sub = filtered[filtered["Crime_Type"] == crime]
                    ax.scatter(
                        sub["Monthly_Cases"], sub["Financial_Loss"],
                        label=crime, alpha=0.65, s=55,
                        color=CRIME_COLORS.get(crime, "#60a5fa"), edgecolors="#0f172a", linewidths=0.4,
                    )
                ax.set_xlabel("Monthly Cases")
                ax.set_ylabel("Financial Loss (₹)")
                ax.set_title("Cases vs Financial Loss")
                ax.legend(framealpha=0.8)
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x/1000)}K"))
                fig.tight_layout()
                render_chart(fig)

            with col_b:
                st.markdown("**Cases vs Arrested**")
                fig, ax = new_fig(7, 5)
                for crime in sorted(filtered["Crime_Type"].unique()):
                    sub = filtered[filtered["Crime_Type"] == crime]
                    ax.scatter(
                        sub["Monthly_Cases"], sub["Arrested"],
                        label=crime, alpha=0.65, s=55,
                        color=CRIME_COLORS.get(crime, "#60a5fa"), edgecolors="#0f172a", linewidths=0.4,
                    )
                    # Best-fit line
                    if len(sub) > 2:
                        z = np.polyfit(sub["Monthly_Cases"], sub["Arrested"], 1)
                        p = np.poly1d(z)
                        xr = np.linspace(sub["Monthly_Cases"].min(), sub["Monthly_Cases"].max(), 100)
                        ax.plot(xr, p(xr), "--", color=CRIME_COLORS.get(crime, "#60a5fa"), alpha=0.5, linewidth=1)
                ax.set_xlabel("Monthly Cases")
                ax.set_ylabel("Arrested")
                ax.set_title("Cases vs Arrests (with Trend Line)")
                ax.legend(framealpha=0.8)
                fig.tight_layout()
                render_chart(fig)

            # Severity scatter
            st.markdown("**Financial Loss vs Arrested — by Severity**")
            sev_map = {"Low": 40, "Medium": 80, "High": 140, "Critical": 220}
            fig, ax = new_fig(12, 5)
            for sev in ["Low", "Medium", "High", "Critical"]:
                sub = filtered[filtered["Severity"] == sev]
                if sub.empty:
                    continue
                ax.scatter(
                    sub["Financial_Loss"], sub["Arrested"],
                    label=sev, alpha=0.70, s=sev_map[sev],
                    color=SEVERITY_COLORS[sev], edgecolors="#0f172a", linewidths=0.5,
                )
            ax.set_xlabel("Financial Loss (₹)")
            ax.set_ylabel("Arrested")
            ax.set_title("Financial Impact vs Arrests Coloured by Severity")
            ax.legend(title="Severity", framealpha=0.8)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x/1000)}K"))
            fig.tight_layout()
            render_chart(fig)

    # ── Quick Insight Cards ───────────────────────────────────────────────────
    st.markdown("<div class='section-header'>💡 Quick Insights</div>", unsafe_allow_html=True)
    if not filtered.empty:
        top_crime  = filtered.groupby("Crime_Type")["Monthly_Cases"].sum().idxmax()
        peak_month = filtered.groupby("Month")["Monthly_Cases"].sum().idxmax()
        worst_city = filtered.groupby("City")["Monthly_Cases"].sum().idxmax()
        top_loss   = filtered.groupby("Crime_Type")["Financial_Loss"].sum().idxmax()

        ic1, ic2, ic3, ic4 = st.columns(4)
        ic1.metric("🏆 Highest Crime",    top_crime,               "Most frequent")
        ic2.metric("📅 Peak Month",       str(peak_month),         "Highest activity")
        ic3.metric("🏙️ Most Affected",   worst_city,              "By case count")
        ic4.metric("💰 Highest Loss Crime", top_loss,              "Financial impact")

# ══════════════════════════════════════════════════════════════════
#  TAB 2 — HOTSPOT MAP
# ══════════════════════════════════════════════════════════════════
with tab_hotspot:
    st.markdown(f"<div class='section-header'>🗺️ Crime Hotspot Map — {hotspot_crime}</div>",
                unsafe_allow_html=True)

    map_data = df[df["Crime_Type"] == hotspot_crime].copy()
    if selected_years:
        map_data = map_data[map_data["Year"].isin(selected_years)]

    st.info(f"Showing **{len(map_data):,}** incidents for **{hotspot_crime}** across all cities. "
            f"Intensity reflects number of monthly cases.")

    # Build Folium map centred on India
    m = folium.Map(
        location=[20.5937, 78.9629],
        zoom_start=5,
        tiles="CartoDB dark_matter",
    )

    if map_style == "Heatmap":
        heat_data = [
            [row["Latitude"], row["Longitude"], row["Monthly_Cases"]]
            for _, row in map_data.iterrows()
        ]
        HeatMap(
            heat_data,
            radius=20,
            blur=15,
            max_zoom=10,
            gradient={
                "0.2": "#1d4ed8",
                "0.4": "#7c3aed",
                "0.6": "#ea580c",
                "0.8": "#dc2626",
                "1.0": "#fbbf24",
            },
        ).add_to(m)
    else:
        # Cluster pins
        cluster = MarkerCluster(name="Crime Incidents").add_to(m)
        crime_icon_color = {
            "Cybercrime": "blue",
            "Robbery":    "orange",
            "Kidnap":     "purple",
            "Assault":    "red",
            "Murder":     "darkred",
        }
        for _, row in map_data.iterrows():
            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=max(4, min(row["Monthly_Cases"] / 8, 18)),
                color=CRIME_COLORS.get(hotspot_crime, "#60a5fa"),
                fill=True,
                fill_opacity=0.75,
                popup=folium.Popup(
                    f"""<b>{row['Crime_Type']}</b><br>
                    City: {row['City']}<br>
                    Month: {row['Month']} {row['Year']}<br>
                    Cases: {row['Monthly_Cases']:,}<br>
                    Severity: {row['Severity']}<br>
                    Arrested: {row['Arrested']:,}""",
                    max_width=220,
                ),
                tooltip=f"{row['City']} · {row['Monthly_Cases']} cases",
            ).add_to(cluster)

    # City label markers
    city_totals = map_data.groupby("City")["Monthly_Cases"].sum().reset_index()
    top_cities  = city_totals.nlargest(5, "Monthly_Cases")
    for _, row in top_cities.iterrows():
        base_lat, base_lon = df[df["City"] == row["City"]][["Latitude", "Longitude"]].mean()
        folium.Marker(
            location=[base_lat, base_lon],
            icon=folium.DivIcon(
                html=f"""<div style='background:#1e3a5f; color:#93c5fd; padding:4px 10px;
                                  border-radius:8px; font-size:11px; font-weight:600;
                                  border:1px solid #3b82f6; white-space:nowrap;'>
                          📍 {row['City']}<br>
                          <span style='color:#f87171;'>{int(row['Monthly_Cases']):,} cases</span>
                         </div>""",
                icon_size=(120, 40),
                icon_anchor=(60, 0),
            ),
        ).add_to(m)

    st_folium(m, width="100%", height=580, returned_objects=[])

    # City ranking table below the map
    st.markdown("<div class='section-header'>🏙️ City Ranking — " + hotspot_crime + "</div>",
                unsafe_allow_html=True)
    ranking = (
        map_data.groupby("City")
        .agg(
            Total_Cases=("Monthly_Cases", "sum"),
            Total_Arrested=("Arrested", "sum"),
            Avg_Financial_Loss=("Financial_Loss", "mean"),
        )
        .reset_index()
        .sort_values("Total_Cases", ascending=False)
    )
    ranking["Arrest_Rate_%"] = (ranking["Total_Arrested"] / ranking["Total_Cases"] * 100).round(1)
    ranking["Avg_Financial_Loss"] = ranking["Avg_Financial_Loss"].apply(lambda x: f"₹{x:,.0f}")
    ranking.index = range(1, len(ranking) + 1)
    st.dataframe(ranking, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
#  TAB 3 — DATA TABLE
# ══════════════════════════════════════════════════════════════════
with tab_table:
    st.markdown("<div class='section-header'>📋 Raw Dataset View</div>", unsafe_allow_html=True)

    col_s1, col_s2 = st.columns([3, 1])
    with col_s2:
        show_n = st.selectbox("Show rows", [25, 50, 100, 250, "All"], index=1)

    display_df = filtered if show_n == "All" else filtered.head(int(show_n))

    st.dataframe(
        display_df.style.applymap(
            lambda v: f"color: {SEVERITY_COLORS.get(v, '#e2e8f0')}; font-weight:600;"
            if v in SEVERITY_COLORS else "",
        ),
        use_container_width=True,
        height=460,
    )

    st.markdown(f"`{len(filtered):,}` records match your current filters.")

    # Download button
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=csv,
        file_name="crime_data_filtered.csv",
        mime="text/csv",
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='footer'>
  🔍 Crime Data Analysis & Pattern Detection &nbsp;|&nbsp;
  Built with Streamlit · Pandas · Seaborn · Folium &nbsp;|&nbsp;
  Data is synthetic and for educational purposes only
</div>
""", unsafe_allow_html=True)
