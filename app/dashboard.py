"""Streamlit dashboard entrypoint for COSRX Feedback Pulse."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.absa import load_absa_models, load_metrics, predict_aspects
from src.insights import (
    DURATION_ORDER,
    SHORT_PRODUCT_MAP,
    breakdown_by_duration,
    breakdown_by_skin_type,
    build_weakness_matrix,
    extract_hidden_complaints,
    generate_priority_recommendations,
)
from src.spike import compute_rolling_aspect_spikes, evaluate_spike_alert

DATA_PATH = ROOT_DIR / "data" / "processed" / "cosrx_reviews_clean.csv"
PHRASES_PATH = ROOT_DIR / "data" / "processed" / "complaint_phrases.csv"
MODELS_DIR = ROOT_DIR / "models"

# ── Palet Warna COSRX (Utama: Putih | Sekunder Setara: Biru & Kuning) ───────
COSRX_CYAN = "#00B2E2"
COSRX_YELLOW = "#FFD100"
COSRX_YELLOW_CHART = "#EAB308"
COSRX_BLACK = "#12161A"
COSRX_WHITE = "#FFFFFF"
COSRX_BG = "#F6F8FA"
COSRX_ICE = "#E6F7FC"
COSRX_CREAM = "#FFF9DC"
COSRX_MUTED = "#4B5563"
COSRX_BORDER = "#E2E8F0"

# Warna khusus status peringatan / bahaya
STATUS_WARN_BG = "#FFF8CC"
STATUS_WARN_BORDER = "#EAB308"
STATUS_DANGER_BG = "#FFEAEA"
STATUS_DANGER_BORDER = "#DC2626"

COSRX_SKU_COLORS = [COSRX_CYAN, COSRX_YELLOW_CHART]
ASPECT_COLOR_MAP = {
    "effectiveness": COSRX_CYAN,
    "packaging": "#0E7490",
    "texture": COSRX_YELLOW_CHART,
    "value_for_money": "#B45309",
}

ASPECT_LABELS = {
    "effectiveness": "Efektivitas",
    "packaging": "Kemasan",
    "texture": "Tekstur",
    "value_for_money": "Harga / Nilai",
}

st.set_page_config(
    page_title="Monitoring Ulasan COSRX",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_cosrx_styles() -> None:
    """Apply balanced COSRX white + cyan + yellow theme with zero tab underline."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {COSRX_BG};
                color: {COSRX_BLACK};
            }}
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                padding-left: 2rem;
                padding-right: 2rem;
                max-width: 1440px;
            }}
            section[data-testid="stSidebar"] {{
                background-color: {COSRX_WHITE};
                border-right: 1px solid {COSRX_BORDER};
            }}
            section[data-testid="stSidebar"] > div {{
                padding-top: 1.25rem;
            }}

            /* ── Widget Accent: COSRX Cyan (tanpa merah bawaan) ── */
            button[kind="primary"] {{
                background-color: {COSRX_CYAN} !important;
                border-color: {COSRX_CYAN} !important;
                color: {COSRX_BLACK} !important;
                font-weight: 700 !important;
                border-radius: 8px !important;
            }}
            button[kind="primary"]:hover {{
                background-color: {COSRX_YELLOW} !important;
                border-color: {COSRX_YELLOW} !important;
                color: {COSRX_BLACK} !important;
            }}
            div[data-baseweb="slider"] div[role="slider"] {{
                background-color: {COSRX_CYAN} !important;
                border-color: {COSRX_CYAN} !important;
            }}
            div[data-baseweb="slider"] > div > div > div {{
                background-color: {COSRX_CYAN} !important;
            }}

            /* ── Tabs: Clean Pill Tanpa Underline ── */
            div[data-baseweb="tab-list"] {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                padding: 0.35rem;
                border-radius: 12px;
                gap: 0.45rem;
                margin-bottom: 0.9rem;
                box-shadow: 0 1px 3px rgba(18, 22, 26, 0.04);
            }}
            div[data-baseweb="tab-highlight"],
            div[data-baseweb="tab-border"] {{
                display: none !important;
                height: 0 !important;
                background: transparent !important;
            }}
            button[data-baseweb="tab"] {{
                font-weight: 600;
                font-size: 0.95rem;
                color: {COSRX_MUTED};
                border-radius: 9px;
                padding: 0.5rem 1.15rem;
                border: none !important;
                background-color: transparent;
                transition: all 0.15s ease;
            }}
            button[data-baseweb="tab"]:hover {{
                background-color: {COSRX_CREAM};
                color: {COSRX_BLACK};
            }}
            button[data-baseweb="tab"][aria-selected="true"] {{
                background-color: {COSRX_CYAN} !important;
                color: {COSRX_BLACK} !important;
                font-weight: 700 !important;
                border: none !important;
                box-shadow: 0 2px 6px rgba(0, 178, 226, 0.25);
            }}

            /* ── Hero Banner ── */
            .hero-banner {{
                background: linear-gradient(95deg, {COSRX_WHITE} 58%, {COSRX_ICE} 79%, {COSRX_CREAM} 100%);
                border: 1px solid {COSRX_BORDER};
                border-top: 4px solid {COSRX_CYAN};
                border-bottom: 4px solid {COSRX_YELLOW};
                border-radius: 14px;
                padding: 1.25rem 1.55rem;
                margin-bottom: 1.1rem;
                box-shadow: 0 2px 8px rgba(18, 22, 26, 0.05);
            }}
            .hero-badge {{
                display: inline-block;
                background-color: {COSRX_YELLOW};
                color: {COSRX_BLACK};
                font-size: 0.72rem;
                font-weight: 800;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                margin-bottom: 0.4rem;
            }}
            .hero-title {{
                font-size: 1.9rem;
                font-weight: 800;
                color: {COSRX_BLACK};
                margin: 0;
                line-height: 1.2;
            }}
            .hero-subtitle {{
                font-size: 0.95rem;
                color: {COSRX_MUTED};
                margin-top: 0.3rem;
                margin-bottom: 0;
            }}

            /* ── Tab Intro Box ── */
            .tab-intro {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-left: 4px solid {COSRX_YELLOW};
                border-right: 4px solid {COSRX_CYAN};
                border-radius: 10px;
                padding: 0.95rem 1.2rem;
                margin-bottom: 1.15rem;
                font-size: 0.93rem;
                color: {COSRX_BLACK};
                line-height: 1.55;
            }}
            .tab-intro span {{
                color: {COSRX_MUTED};
            }}

            /* ── KPI Cards ── */
            div[data-testid="stMetric"] {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-top: 4px solid {COSRX_CYAN};
                border-radius: 12px;
                padding: 0.9rem 1.05rem;
                box-shadow: 0 2px 6px rgba(18, 22, 26, 0.04);
            }}
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(even) div[data-testid="stMetric"] {{
                border-top-color: {COSRX_YELLOW};
            }}
            div[data-testid="stMetricLabel"] {{
                color: {COSRX_MUTED};
                font-weight: 600;
                font-size: 0.85rem;
            }}
            div[data-testid="stMetricValue"] {{
                color: {COSRX_BLACK};
                font-weight: 800;
            }}

            /* ── Plotly Container ── */
            div[data-testid="stPlotlyChart"] {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-radius: 12px;
                padding: 0;
                overflow: hidden;
                box-sizing: border-box;
                width: 100%;
                box-shadow: 0 2px 6px rgba(18, 22, 26, 0.04);
                margin-bottom: 0.75rem;
            }}

            /* ── Cards ── */
            .priority-card {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-top: 4px solid {COSRX_YELLOW};
                border-left: 4px solid {COSRX_CYAN};
                border-radius: 12px;
                padding: 1.05rem 1.2rem;
                margin-bottom: 0.6rem;
                box-shadow: 0 2px 6px rgba(18, 22, 26, 0.04);
            }}
            .priority-card h4 {{
                margin: 0 0 0.5rem 0;
                color: {COSRX_BLACK};
                font-size: 1.02rem;
                font-weight: 700;
            }}
            .priority-pill {{
                display: inline-block;
                background-color: {COSRX_ICE};
                color: {COSRX_BLACK};
                border: 1px solid #B6E7F5;
                font-size: 0.78rem;
                font-weight: 600;
                padding: 0.16rem 0.55rem;
                border-radius: 6px;
                margin-right: 0.3rem;
                margin-top: 0.3rem;
            }}
            .priority-pill-yellow {{
                background-color: {COSRX_CREAM};
                border-color: #F3D966;
            }}
            .pred-card {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-top: 4px solid {COSRX_CYAN};
                border-radius: 12px;
                padding: 0.9rem 1rem;
                text-align: center;
                box-shadow: 0 2px 6px rgba(18, 22, 26, 0.04);
            }}
            .pred-card-warn {{
                background-color: {STATUS_WARN_BG};
                border-color: {STATUS_WARN_BORDER};
                border-top: 4px solid {STATUS_WARN_BORDER};
            }}
            .pred-aspect {{
                font-size: 0.85rem;
                font-weight: 600;
                color: {COSRX_MUTED};
                margin-bottom: 0.35rem;
            }}
            .pred-label {{
                font-size: 1.05rem;
                font-weight: 800;
                color: {COSRX_BLACK};
            }}

            /* ── Alert Banner ── */
            .alert-strip {{
                border-radius: 10px;
                padding: 0.95rem 1.2rem;
                margin: 0.75rem 0 1rem 0;
                border: 1px solid #B6E7F5;
                background-color: {COSRX_ICE};
                color: {COSRX_BLACK};
                font-size: 0.95rem;
                line-height: 1.5;
            }}
            .alert-strip-warn {{
                background-color: {STATUS_WARN_BG};
                border-color: {STATUS_WARN_BORDER};
            }}
            .alert-strip-spike {{
                background-color: {STATUS_DANGER_BG};
                border-color: {STATUS_DANGER_BORDER};
            }}

            /* ── Wrapped Review Table (kalimat panjang tampil utuh) ── */
            .wrap-table-container {{
                width: 100%;
                overflow-x: auto;
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-radius: 10px;
                box-shadow: 0 2px 6px rgba(18, 22, 26, 0.04);
                margin-bottom: 1rem;
            }}
            table.wrap-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 0.88rem;
                color: {COSRX_BLACK};
            }}
            table.wrap-table thead th {{
                background-color: {COSRX_ICE};
                color: {COSRX_BLACK};
                font-weight: 700;
                text-align: left;
                padding: 0.7rem 0.85rem;
                border-bottom: 2px solid {COSRX_CYAN};
                white-space: nowrap;
            }}
            table.wrap-table tbody td {{
                padding: 0.75rem 0.85rem;
                border-bottom: 1px solid {COSRX_BORDER};
                vertical-align: top;
                white-space: normal;
                word-wrap: break-word;
                overflow-wrap: anywhere;
                line-height: 1.55;
            }}
            table.wrap-table tbody tr:nth-child(even) {{
                background-color: #FAFCFD;
            }}
            table.wrap-table tbody tr:last-child td {{
                border-bottom: none;
            }}

            /* ── Sidebar & Info Boxes ── */
            .sidebar-brand {{
                background: linear-gradient(135deg, {COSRX_ICE} 0%, {COSRX_CREAM} 100%);
                border: 1px solid {COSRX_BORDER};
                border-left: 4px solid {COSRX_CYAN};
                border-right: 4px solid {COSRX_YELLOW};
                padding: 0.85rem 0.95rem;
                border-radius: 10px;
                margin-bottom: 1rem;
            }}
            .rule-box {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-left: 4px solid {COSRX_CYAN};
                border-radius: 10px;
                padding: 0.8rem 1rem;
                margin-bottom: 0.75rem;
                font-size: 0.9rem;
                color: {COSRX_BLACK};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig, y_title: str = "", x_title: str = ""):
    """Apply clean COSRX styling with generous margins so labels never clip."""
    fig.update_layout(
        plot_bgcolor=COSRX_WHITE,
        paper_bgcolor=COSRX_WHITE,
        font=dict(color=COSRX_BLACK, family="sans-serif", size=12),
        title=dict(
            font=dict(size=15, color=COSRX_BLACK),
            x=0.01,
            xanchor="left",
            y=0.96,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(color=COSRX_BLACK, size=12),
        ),
        margin=dict(l=58, r=28, t=82, b=52),
        hovermode="x unified",
    )
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(color=COSRX_MUTED, size=12), standoff=10),
        showgrid=False,
        linecolor="#CBD5E1",
        tickfont=dict(color=COSRX_BLACK),
        automargin=True,
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(color=COSRX_MUTED, size=12), standoff=10),
        gridcolor="#EDF2F7",
        zeroline=False,
        tickfont=dict(color=COSRX_BLACK),
        automargin=True,
    )
    return fig


def render_wrapped_table(df: pd.DataFrame, wide_cols: set[str] | None = None) -> None:
    """Render DataFrame as an HTML table so long review text wraps completely across lines."""
    if df.empty:
        return
    wide_cols = wide_cols or set()
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = "" if pd.isna(row[col]) else str(row[col])
            style_attr = ' style="min-width: 340px;"' if col in wide_cols else ""
            cells.append(f"<td{style_attr}>{html.escape(val)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="wrap-table-container">'
        f'<table class="wrap-table"><thead><tr>{headers}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _extract_aspect_prediction(row: pd.Series, aspect_key: str) -> str:
    """Safely read predicted label for an aspect regardless of exact column suffix."""
    candidates = [
        aspect_key,
        f"{aspect_key}_label",
        f"{aspect_key}_pred",
        f"pred_{aspect_key}",
    ]
    col_name = next((c for c in candidates if c in row.index), None)
    if col_name is None:
        col_name = next(
            (c for c in row.index if aspect_key in str(c) and "prob" not in str(c).lower()),
            None,
        )
    if col_name is None:
        return "-"
    val = str(row[col_name]).strip()
    if "perlu" in val.lower() or "neg" in val.lower() or val == "1":
        return "Perlu Perhatian"
    if "positif" in val.lower() or "pos" in val.lower() or val == "0":
        return "Positif"
    return val


@st.cache_data
def load_reviews_data() -> pd.DataFrame:
    """Load cleaned COSRX reviews dataset."""
    df = pd.read_csv(DATA_PATH)
    df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601", utc=True)
    return df.sort_values("created_at").reset_index(drop=True)


@st.cache_data
def load_complaint_phrases() -> pd.DataFrame:
    """Load extracted complaint phrases if available."""
    if not PHRASES_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(PHRASES_PATH)


@st.cache_resource
def get_models():
    """Load trained ABSA models."""
    return load_absa_models(MODELS_DIR)


@st.cache_resource
def get_metrics() -> dict:
    """Load dynamic evaluation metrics from models/metrics.json."""
    return load_metrics(MODELS_DIR)


def render_sidebar(df: pd.DataFrame) -> dict:
    """Render concise sidebar filters."""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <div style="font-weight:800;font-size:1.05rem;color:{COSRX_BLACK};">
                🧴 Monitoring Ulasan COSRX
            </div>
            <div style="font-size:0.8rem;color:{COSRX_MUTED};margin-top:0.2rem;">
                Pemantau Kualitas Produk dari Ulasan Pelanggan
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("**Filter Data**")
    st.sidebar.caption(
        "Pilihan ini langsung mengatur data pada **Tab 1 (Performa Produk)** dan pemilihan produk di **Tab 2 (Pantau Lonjakan)**."
    )

    product_options = {"Semua Produk": None}
    for pid, pname in sorted(SHORT_PRODUCT_MAP.items()):
        product_options[pname] = pid

    selected_prod_label = st.sidebar.selectbox("Pilih Produk", list(product_options.keys()))
    selected_pid = product_options[selected_prod_label]

    skin_options = ["Semua"] + sorted(df["primary_skin_type"].dropna().unique().tolist())
    selected_skin = st.sidebar.selectbox("Tipe Kulit", skin_options)

    dur_options = ["Semua"] + [d for d in DURATION_ORDER if d in df["duration_of_used"].dropna().unique()]
    selected_dur = st.sidebar.selectbox("Lama Pemakaian", dur_options)

    st.sidebar.divider()
    st.sidebar.caption(
        "Sumber data: ulasan konsumen Sociolla (2018–2023) untuk 2 produk unggulan COSRX."
    )

    return {
        "product_id": selected_pid,
        "product_label": selected_prod_label,
        "skin_type": selected_skin,
        "duration": selected_dur,
    }


def render_tab_weakness_matrix(
    df: pd.DataFrame,
    phrases_df: pd.DataFrame,
    filters: dict,
) -> None:
    """Tab 1: Executive overview of product strengths, weaknesses, hidden complaints, & priority actions."""
    st.subheader("Performa & Kelemahan Produk")
    st.markdown(
        """
        <div class="tab-intro">
            <strong>Kegunaan tab ini:</strong><br/>
            <span>
                Membantu melihat kelebihan dan kelemahan <strong>Advanced Snail 92</strong> serta
                <strong>Aloe Soothing Sun Cream</strong> pada 4 aspek penilaian pelanggan
                (<em>Efektivitas</em>, <em>Kemasan</em>, <em>Tekstur</em>, dan <em>Harga / Nilai</em>).
                Di sini juga terlihat keluhan tersembunyi di balik ulasan bintang tinggi sehingga tim produk
                bisa memprioritaskan perbaikan yang paling berdampak bagi pembeli.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filtered = df.copy()
    if filters["product_id"] is not None:
        filtered = filtered[filtered["product_id"] == filters["product_id"]]
    if filters["skin_type"] != "Semua":
        filtered = filtered[filtered["primary_skin_type"] == filters["skin_type"]]
    if filters["duration"] != "Semua":
        filtered = filtered[filtered["duration_of_used"] == filters["duration"]]

    if filtered.empty:
        st.warning("Tidak ada ulasan untuk kombinasi filter ini. Coba pilih opsi lain di sidebar.")
        return

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric("Total Ulasan", f"{len(filtered):,}")
    k2.metric("Rata-Rata Rating", f"{filtered['star_avg'].mean():.2f} / 5")
    k3.metric("Merekomendasikan", f"{(filtered['is_recommended'] == 'yes').mean() * 100:.1f}%")
    hc_summary, hc_df = extract_hidden_complaints(filtered)
    hc_total = int(hc_summary["hidden_complaints"].sum()) if not hc_summary.empty else 0
    k4.metric(
        "Hidden Complaints",
        f"{hc_total:,}",
        help="Jumlah ulasan positif (≥4 bintang & merekomendasikan) yang tetap menyelipkan keluhan nyata.",
    )

    st.markdown("")
    matrix_df = build_weakness_matrix(filtered)
    matrix_plot = matrix_df.copy()
    matrix_plot["aspect_label"] = matrix_plot["aspect"].map(ASPECT_LABELS).fillna(matrix_plot["aspect"])

    col1, col2 = st.columns(2, gap="large")
    with col1:
        fig_mean = px.bar(
            matrix_plot,
            x="aspect_label",
            y="mean_star",
            color="product_short",
            barmode="group",
            title="Rata-Rata Skor per Aspek (Makin Tinggi Makin Baik)",
            range_y=[3.8, 5.05],
            color_discrete_sequence=COSRX_SKU_COLORS,
            text_auto=".2f",
        )
        fig_mean.update_traces(
            textposition="outside",
            textfont=dict(color=COSRX_BLACK, size=11),
            cliponaxis=False,
        )
        st.plotly_chart(
            style_plotly_fig(fig_mean, y_title="Skor Rata-Rata", x_title="Aspek"),
            use_container_width=True,
        )

    with col2:
        max_pct = float(matrix_plot["pct_le_2"].max()) if not matrix_plot.empty else 2.5
        fig_pct = px.bar(
            matrix_plot,
            x="aspect_label",
            y="pct_le_2",
            color="product_short",
            barmode="group",
            title="Persentase Ulasan Kecewa ≤2 Bintang (Makin Tinggi Makin Perlu Dicek)",
            range_y=[0, max(2.5, max_pct * 1.25)],
            color_discrete_sequence=COSRX_SKU_COLORS,
            text_auto=".2f",
        )
        fig_pct.update_traces(
            textposition="outside",
            textfont=dict(color=COSRX_BLACK, size=11),
            cliponaxis=False,
        )
        st.plotly_chart(
            style_plotly_fig(fig_pct, y_title="% Ulasan ≤2 Bintang", x_title="Aspek"),
            use_container_width=True,
        )

    st.divider()
    st.markdown("### Hidden Complaints (Keluhan Tersembunyi di Ulasan Positif)")
    st.caption(
        "Ulasan berbintang tinggi sering tetap menyimpan masukan perbaikan penting dari pembeli setia. "
        "Bagian ini menampilkan ulasan yang memberi **≥4 bintang di semua aspek dan merekomendasikan produk**, "
        "tetapi tetap menyebut keluhan nyata (bukan kalimat positif seperti *\"tidak lengket\"*)."
    )
    st.dataframe(hc_summary, use_container_width=True, hide_index=True)
    if not hc_df.empty:
        with st.expander("Lihat Contoh Ulasan Hidden Complaints (Teks Lengkap)"):
            sample_hc = hc_df[["product_name", "primary_skin_type", "is_repurchase", "details"]].head(8).copy()
            sample_hc.columns = ["Produk", "Tipe Kulit", "Beli Ulang", "Isi Ulasan"]
            render_wrapped_table(sample_hc, wide_cols={"Isi Ulasan"})

    st.divider()
    st.markdown("### Prioritas Perbaikan Utama")
    st.caption(
        "Ringkasan aspek dengan skor paling rendah dan keluhan yang paling sering disebut pada masing-masing produk."
    )
    recs = generate_priority_recommendations(filtered, phrases_df)
    rec_cols = st.columns(max(1, len(recs)), gap="large")
    for col_ui, rec in zip(rec_cols, recs):
        aspect_id = ASPECT_LABELS.get(rec["weakest_aspect"], rec["weakest_aspect"])
        if rec["top_complaint_phrases"]:
            phrases_html = "".join(
                f'<span class="priority-pill {"priority-pill-yellow" if i % 2 == 1 else ""}">{p}</span>'
                for i, p in enumerate(rec["top_complaint_phrases"])
            )
        else:
            phrases_html = '<span class="priority-pill">-</span>'
        with col_ui:
            st.markdown(
                f"""
                <div class="priority-card">
                    <h4>🧴 {rec['product_short']}</h4>
                    <div style="font-size:0.92rem;color:{COSRX_BLACK};line-height:1.6;">
                        <strong>Aspek paling perlu perhatian:</strong> {aspect_id}
                        (skor <b>{rec['weakest_mean_star']:.2f}</b> · <b>{rec['weakest_pct_le_2']:.2f}%</b> ulasan ≤2 bintang)<br/>
                        <strong>Hidden complaints:</strong> <b>{rec['hidden_complaint_pct']:.2f}%</b> pelanggan setia memberi catatan
                    </div>
                    <div style="margin-top:0.65rem;">
                        <div style="font-size:0.8rem;color:{COSRX_MUTED};font-weight:600;">
                            Keluhan yang paling sering disebut:
                        </div>
                        {phrases_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Lihat Rincian Berdasarkan Tipe Kulit & Lama Pemakaian"):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Berdasarkan Tipe Kulit Utama**")
            st.dataframe(breakdown_by_skin_type(filtered), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Berdasarkan Lama Pemakaian**")
            st.dataframe(breakdown_by_duration(filtered), use_container_width=True, hide_index=True)


def render_tab_live_replay(df: pd.DataFrame, filters: dict) -> None:
    """Tab 2: Replay monitor with tick selector, reading guide, and full-text evidence table."""
    st.subheader("Pantau Lonjakan Keluhan (Live Replay Monitor)")
    st.markdown(
        """
        <div class="tab-intro">
            <strong>Kegunaan tab ini:</strong><br/>
            <span>
                Mensimulasikan pemantauan ulasan pelanggan yang masuk dari waktu ke waktu secara berurutan.
                Dengan tab ini, tim bisa langsung mengetahui <strong>kapan sebuah keluhan mulai melonjak tidak wajar</strong>
                (misalnya keluhan kemasan atau tekstur naik drastis pada bulan tertentu) serta membaca langsung
                isi ulasan asli yang memicu peringatan tersebut.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pid = filters["product_id"] or 6383
    prod_df = df[df["product_id"] == pid].sort_values("created_at").reset_index(drop=True)
    prod_label = SHORT_PRODUCT_MAP.get(pid, str(pid))

    if prod_df.empty:
        st.warning("Data ulasan belum tersedia untuk produk ini.")
        return

    if filters["product_id"] is None:
        st.caption(f"Menampilkan **{prod_label}**. Pilih produk lain di sidebar kiri jika ingin mengganti.")

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1.1, 1], gap="medium")
    with c_ctrl1:
        is_streaming = st.toggle(
            "Putar Simulasi Otomatis",
            value=False,
            help="Jika aktif, ulasan baru akan ditambahkan otomatis setiap 2 detik untuk mensimulasikan aliran data nyata.",
        )
    with c_ctrl2:
        step_size = st.selectbox(
            "Ulasan per tick",
            [100, 250, 500],
            index=1,
            help="Banyaknya ulasan tambahan yang diproses setiap 2 detik saat simulasi berjalan otomatis.",
        )
    with c_ctrl3:
        st.write("")
        if st.button("Ulangi dari Awal", use_container_width=True):
            st.session_state[f"replay_idx_{pid}"] = min(600, len(prod_df))

    with st.expander("Cara Membaca Status Peringatan & Grafik"):
        st.markdown(
            """
Setiap bulan, sistem membandingkan **persentase keluhan** dengan rata-rata **6 bulan sebelumnya**:
- **🟢 Aman:** Tingkat keluhan masih normal dan stabil dibanding bulan-bulan sebelumnya.
- **🟡 Waspada:** Keluhan mulai naik cukup terasa. Sebaiknya pantau ulasan terbaru pada aspek yang ditandai.
- **🔴 Lonjakan:** Keluhan melonjak tajam di atas batas normal. Perlu segera cek tabel ulasan bukti di bawah untuk mengetahui akar masalahnya.

**Cara membaca grafik:**
- Sumbu mendatar menunjukkan **bulan** dan sumbu tegak menunjukkan **persentase ulasan bermasalah** pada tiap aspek.
- Semakin tinggi garis suatu aspek, semakin besar porsi pelanggan yang merasa kurang puas pada bulan tersebut.
            """
        )

    state_key = f"replay_idx_{pid}"
    if state_key not in st.session_state:
        st.session_state[state_key] = len(prod_df)

    run_every = 2 if is_streaming else None

    @st.fragment(run_every=run_every)
    def _live_monitor_fragment() -> None:
        if is_streaming:
            next_idx = st.session_state[state_key] + step_size
            if next_idx > len(prod_df):
                next_idx = min(600, len(prod_df))
            st.session_state[state_key] = next_idx

        current_n = st.slider(
            f"Jumlah ulasan yang sudah masuk ({prod_label})",
            min_value=min(200, len(prod_df)),
            max_value=len(prod_df),
            value=min(st.session_state[state_key], len(prod_df)),
            step=50,
            key=f"slider_{pid}",
            help="Geser manual ke kiri/kanan untuk melihat kondisi keluhan pada periode waktu tertentu.",
        )
        st.session_state[state_key] = current_n

        replay_slice = prod_df.iloc[:current_n].copy()
        ts_df = compute_rolling_aspect_spikes(replay_slice, product_id=pid, freq="M")
        alert = evaluate_spike_alert(replay_slice, product_id=pid, freq="M")

        status_text = str(alert["status"])
        trigger_id = ASPECT_LABELS.get(str(alert["trigger_aspect"]), str(alert["trigger_aspect"]))
        ratio_pct = f"{alert['complaint_ratio'] * 100:.1f}%"

        strip_cls = "alert-strip"
        advice = "Tingkat keluhan masih dalam batas wajar dibanding 6 bulan sebelumnya."
        if "Lonjakan" in status_text or "Spike" in status_text:
            strip_cls = "alert-strip alert-strip-spike"
            advice = f"Perlu segera dicek: keluhan pada aspek <strong>{trigger_id}</strong> melonjak tajam ({ratio_pct})."
        elif "Waspada" in status_text or "Warning" in status_text:
            strip_cls = "alert-strip alert-strip-warn"
            advice = f"Mulai naik: pantau ulasan terbaru pada aspek <strong>{trigger_id}</strong> ({ratio_pct})."

        st.markdown(
            f"""
            <div class="{strip_cls}">
                <strong>{status_text}</strong>  ·  Periode: <strong>{alert['period']}</strong>
                 ·  Fokus Aspek: <strong>{trigger_id}</strong>
                 ·  Rasio Keluhan: <strong>{ratio_pct}</strong><br/>
                <span style="color:{COSRX_BLACK};">{advice}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not ts_df.empty:
            ts_plot = ts_df.copy()
            ts_plot["aspect_label"] = ts_plot["aspect"].map(ASPECT_LABELS).fillna(ts_plot["aspect"])
            color_map_id = {ASPECT_LABELS.get(k, k): v for k, v in ASPECT_COLOR_MAP.items()}
            fig_ts = px.line(
                ts_plot,
                x="period",
                y="complaint_ratio",
                color="aspect_label",
                title=f"Tren Persentase Keluhan Bulanan — {prod_label} ({current_n:,} / {len(prod_df):,} ulasan)",
                color_discrete_map=color_map_id,
                markers=True,
            )
            fig_ts.update_yaxes(tickformat=".0%")
            st.plotly_chart(
                style_plotly_fig(fig_ts, y_title="Persentase Keluhan", x_title="Bulan"),
                use_container_width=True,
            )

        if alert["evidence_reviews"]:
            st.markdown("**Contoh Ulasan yang Memicu Perhatian (Teks Lengkap)**")
            st.caption(
                "Seluruh isi ulasan ditampilkan utuh agar tim bisa langsung memahami keluhan pelanggan tanpa ada kalimat yang terpotong."
            )
            evidence_df = pd.DataFrame(alert["evidence_reviews"]).head(6).copy()
            wide_cols = {c for c in evidence_df.columns if "detail" in c.lower() or "review" in c.lower() or "ulasan" in c.lower()}
            render_wrapped_table(evidence_df, wide_cols=wide_cols or {"details"})

    _live_monitor_fragment()


def render_tab_review_analyzer(models: dict, metrics: dict) -> None:
    """Tab 3: Clean 4-card single prediction, strict CSV import/export, and metrics summary."""
    st.subheader("Cek Sentimen Ulasan Baru (Review Analyzer)")
    st.markdown(
        """
        <div class="tab-intro">
            <strong>Kegunaan tab ini:</strong><br/>
            <span>
                Digunakan untuk mengecek ulasan baru (baik 1 ulasan maupun banyak ulasan sekaligus lewat CSV)
                tanpa harus membacanya satu per satu. Sistem akan menilai 4 aspek produk —
                <em>Efektivitas</em>, <em>Kemasan</em>, <em>Tekstur</em>, dan <em>Harga / Nilai</em> —
                lalu memberi tanda <strong>Positif</strong> (estimasi ≥4 bintang) atau
                <strong>Perlu Perhatian</strong> (estimasi ≤3 bintang) untuk membantu tim CS dan produk merespons lebih cepat.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_text = st.text_area(
        "Tulis atau tempel 1 ulasan pelanggan:",
        value="Melembapkan banget tapi kemasan jar kurang higienis karena tidak ada spatula dan agak mahal.",
        height=105,
    )

    if st.button("Cek Hasil Analisis", type="primary"):
        if not sample_text.strip():
            st.warning("Teks ulasan tidak boleh kosong.")
        elif not models:
            st.error("Model belum siap digunakan.")
        else:
            preds = predict_aspects([sample_text], models)
            row = preds.iloc[0]
            st.markdown("**Ringkasan Hasil per Aspek**")
            cards = st.columns(4, gap="medium")
            for col_ui, (asp_key, asp_label) in zip(cards, ASPECT_LABELS.items()):
                label = _extract_aspect_prediction(row, asp_key)
                is_warn = label == "Perlu Perhatian"
                cls = "pred-card pred-card-warn" if is_warn else "pred-card"
                icon = "⚠️" if is_warn else "✅"
                with col_ui:
                    st.markdown(
                        f"""
                        <div class="{cls}">
                            <div class="pred-aspect">{asp_label}</div>
                            <div class="pred-label">{icon} {label}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.caption("Hasil ini merupakan estimasi otomatis berbasis teks ulasan.")

    st.divider()
    st.markdown("### Analisis Banyak Ulasan Sekaligus (Impor & Ekspor CSV)")
    st.markdown(
        """
        <div class="rule-box">
            <strong>Aturan file yang wajib dipenuhi agar tidak error:</strong>
            <ul style="margin:0.35rem 0 0 1.2rem;padding:0;">
                <li>Format file wajib <strong>.csv</strong>.</li>
                <li>Harus berisi <strong>tepat 1 kolom</strong> dengan nama persis <code>details</code> (huruf kecil semua, tanpa spasi).</li>
                <li>Maksimal <strong>100 baris</strong> ulasan per sekali proses.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    template_df = pd.DataFrame(
        {
            "details": [
                "Teksturnya ringan dan cepat meresap, tidak bikin berminyak.",
                "Cocok di kulit tapi harganya agak mahal dan kemasannya kurang higienis.",
            ]
        }
    )
    st.download_button(
        label="⬇️ Download Template CSV",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_ulasan_cosrx.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Pilih file CSV sesuai aturan di atas", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"File tidak dapat dibaca sebagai CSV: {exc}")
            return

        cols = [str(c) for c in batch_df.columns]
        if cols != ["details"]:
            st.error(
                f"Format kolom tidak sesuai. File wajib memiliki **tepat 1 kolom** bernama `details`, "
                f"tetapi ditemukan kolom: `{cols}`. Silakan gunakan tombol **Download Template CSV** di atas."
            )
            return

        clean_batch = batch_df.copy()
        clean_batch["details"] = clean_batch["details"].fillna("").astype(str).str.strip()
        clean_batch = clean_batch[clean_batch["details"] != ""].reset_index(drop=True)

        if clean_batch.empty:
            st.warning("File tidak memiliki teks ulasan yang terisi.")
            return

        if len(clean_batch) > 100:
            st.warning(f"Ditemukan {len(clean_batch):,} baris. Sistem hanya memproses **100 baris pertama**.")
            clean_batch = clean_batch.head(100).copy()

        if not models:
            st.error("Model belum siap digunakan.")
            return

        raw_preds = predict_aspects(clean_batch["details"], models)
        export_df = pd.DataFrame({"details": clean_batch["details"]})
        for asp_key, asp_label in ASPECT_LABELS.items():
            export_df[asp_label] = [
                _extract_aspect_prediction(raw_preds.iloc[i], asp_key)
                for i in range(len(raw_preds))
            ]

        st.success(f"Selesai menganalisis **{len(export_df):,}** ulasan.")
        render_wrapped_table(export_df, wide_cols={"details"})

        st.download_button(
            label="📥 Download Hasil Prediksi (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_cosrx.csv",
            mime="text/csv",
            type="primary",
        )

    aspects_metrics = metrics.get("aspects", {})
    if aspects_metrics:
        st.divider()
        st.markdown("### Ringkasan Metrik Evaluasi Model")
        st.caption(
            "Menunjukkan seberapa dapat diandalkannya prediksi sistem pada data uji "
            "(dibaca langsung dari `models/metrics.json`)."
        )
        metrics_rows = [
            {
                "Aspek": ASPECT_LABELS.get(asp, asp),
                "Macro F1": round(m.get("macro_f1", 0), 4),
                "Precision (≤3)": round(m.get("attention_precision", 0), 4),
                "Recall (≤3)": round(m.get("attention_recall", 0), 4),
                "F2-Score": round(m.get("attention_f2", 0), 4),
                "PR-AUC": round(m.get("pr_auc", 0), 4),
                "Jumlah Data Uji": m.get("n_test"),
            }
            for asp, m in aspects_metrics.items()
        ]
        st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

        with st.expander("Panduan Singkat Membaca Metrik Evaluasi"):
            st.markdown(
                """
- **Macro F1:** Ukuran keseimbangan ketepatan model saat menebak ulasan *Positif* maupun *Perlu Perhatian*.
- **Recall (≤3):** Persentase ulasan bermasalah asli yang **berhasil tertangkap** oleh sistem.
- **Precision (≤3):** Dari semua ulasan yang ditandai *Perlu Perhatian*, seberapa besar yang benar-benar berisi keluhan asli.
- **F2-Score:** Nilai gabungan yang memberi bobot lebih besar ke *Recall* agar keluhan pelanggan tidak mudah terlewat.
- **PR-AUC:** Gambaran kualitas pemisahan ulasan keluhan di tengah mayoritas ulasan positif.
- **Jumlah Data Uji:** Banyaknya ulasan uji yang tidak ikut dipakai saat melatih model.
                """
            )


def main() -> None:
    inject_cosrx_styles()

    df = load_reviews_data()
    phrases_df = load_complaint_phrases()
    models = get_models()
    metrics = get_metrics()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">Pemantau Kualitas Produk</div>
            <h1 class="hero-title">Monitoring Ulasan COSRX</h1>
            <p class="hero-subtitle">
                Ringkasan kelebihan, keluhan tersembunyi, dan tren masalah pelanggan dari ulasan produk COSRX.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filters = render_sidebar(df)

    tab1, tab2, tab3 = st.tabs([
        "📊 Performa Produk",
        "⚡ Pantau Lonjakan",
        "🔎 Cek Ulasan",
    ])
    with tab1:
        render_tab_weakness_matrix(df, phrases_df, filters)
    with tab2:
        render_tab_live_replay(df, filters)
    with tab3:
        render_tab_review_analyzer(models, metrics)


if __name__ == "__main__":
    main()