"""Streamlit dashboard entrypoint for COSRX Feedback Pulse."""

from __future__ import annotations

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
COSRX_CYAN_DARK = "#008EB5"
COSRX_YELLOW = "#FFD100"
COSRX_YELLOW_CHART = "#EAB308"  # Kuning kontras tinggi untuk bar/garis di atas putih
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

# Perbandingan 2 SKU: Biru COSRX vs Kuning Amber (seimbang & ramah dibaca)
COSRX_SKU_COLORS = [COSRX_CYAN, COSRX_YELLOW_CHART]
ASPECT_COLOR_MAP = {
    "effectiveness": COSRX_CYAN,
    "packaging": "#0E7490",
    "texture": COSRX_YELLOW_CHART,
    "value_for_money": "#B45309",
}

st.set_page_config(
    page_title="COSRX Feedback Pulse",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_cosrx_styles() -> None:
    """Apply balanced COSRX white + cyan + yellow theme with zero tab underline."""
    st.markdown(
        f"""
        <style>
            /* ── Canvas & Layout Margin ── */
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

            /* ── Anti-Merah Bawaan Streamlit pada Widget Interaktif ── */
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
            div[data-baseweb="tab-highlight"] {{
                display: none !important;
                height: 0 !important;
                background: transparent !important;
            }}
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
                border-bottom: none !important;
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
                border-bottom: none !important;
                box-shadow: 0 2px 6px rgba(0, 178, 226, 0.25);
            }}

            /* ── Hero Banner: Dominan Putih, Aksen Biru & Kuning Setara ── */
            .hero-banner {{
                background: linear-gradient(95deg, {COSRX_WHITE} 58%, {COSRX_ICE} 79%, {COSRX_CREAM} 100%);
                border: 1px solid {COSRX_BORDER};
                border-top: 4px solid {COSRX_CYAN};
                border-bottom: 4px solid {COSRX_YELLOW};
                border-radius: 14px;
                padding: 1.35rem 1.6rem;
                margin-bottom: 1.15rem;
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
                padding: 0.22rem 0.7rem;
                border-radius: 999px;
                margin-bottom: 0.45rem;
            }}
            .hero-title {{
                font-size: 1.95rem;
                font-weight: 800;
                color: {COSRX_BLACK};
                margin: 0;
                line-height: 1.2;
            }}
            .hero-subtitle {{
                font-size: 0.96rem;
                color: {COSRX_MUTED};
                margin-top: 0.35rem;
                margin-bottom: 0;
            }}

            /* ── Tab Intro Box ── */
            .tab-intro {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-left: 4px solid {COSRX_YELLOW};
                border-right: 4px solid {COSRX_CYAN};
                border-radius: 10px;
                padding: 0.9rem 1.2rem;
                margin-bottom: 1.2rem;
                font-size: 0.93rem;
                color: {COSRX_BLACK};
                line-height: 1.5;
            }}
            .tab-intro span {{
                color: {COSRX_MUTED};
            }}

            /* ── KPI Cards: Putih dengan Aksen Biru & Kuning Selang-Seling ── */
            div[data-testid="stMetric"] {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-top: 4px solid {COSRX_CYAN};
                border-radius: 12px;
                padding: 0.95rem 1.1rem;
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

            /* ── Wrapper Kartu Grafik Plotly ── */
            div[data-testid="stPlotlyChart"] {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-radius: 12px;
                padding: 0.5rem 0.65rem 0.25rem 0.65rem;
                box-shadow: 0 2px 6px rgba(18, 22, 26, 0.04);
                margin-bottom: 0.75rem;
            }}

            /* ── Priority Cards ── */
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

            /* ── Alert Strip ── */
            .alert-strip {{
                border-radius: 10px;
                padding: 0.9rem 1.15rem;
                margin: 0.75rem 0 1rem 0;
                border: 1px solid #B6E7F5;
                background-color: {COSRX_ICE};
                color: {COSRX_BLACK};
                font-size: 0.92rem;
            }}
            .alert-strip-warn {{
                background-color: {STATUS_WARN_BG};
                border-color: {STATUS_WARN_BORDER};
            }}
            .alert-strip-spike {{
                background-color: {STATUS_DANGER_BG};
                border-color: {STATUS_DANGER_BORDER};
            }}

            /* ── Sidebar Card ── */
            .sidebar-brand {{
                background: linear-gradient(135deg, {COSRX_ICE} 0%, {COSRX_CREAM} 100%);
                border: 1px solid {COSRX_BORDER};
                border-left: 4px solid {COSRX_CYAN};
                border-right: 4px solid {COSRX_YELLOW};
                padding: 0.85rem 0.95rem;
                border-radius: 10px;
                margin-bottom: 1rem;
            }}
            .model-card {{
                background-color: {COSRX_WHITE};
                border: 1px solid {COSRX_BORDER};
                border-left: 3px solid {COSRX_CYAN};
                border-radius: 8px;
                padding: 0.45rem 0.65rem;
                margin-bottom: 0.45rem;
                font-size: 0.78rem;
            }}
            .model-card-alt {{
                border-left-color: {COSRX_YELLOW};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig, y_title: str = "", x_title: str = ""):
    """Apply clean COSRX styling with generous margins so axis labels never clip."""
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


def render_sidebar(df: pd.DataFrame, metrics: dict) -> dict:
    """Render sidebar filters and dynamic model evaluation summary."""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <div style="font-weight:800;font-size:1.05rem;color:{COSRX_BLACK};">
                🧴 COSRX Feedback Pulse
            </div>
            <div style="font-size:0.8rem;color:{COSRX_MUTED};margin-top:0.2rem;">
                Pemantau Kelemahan Produk Berbasis Ulasan Konsumen
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("**Filter Analisis**")
    st.sidebar.caption(
        "Filter ini langsung berlaku pada **Tab 1 (Weakness Matrix)** dan pemilihan produk di **Tab 2**."
    )

    product_options = {"Semua Produk": None}
    for pid, pname in sorted(SHORT_PRODUCT_MAP.items()):
        product_options[pname] = pid

    selected_prod_label = st.sidebar.selectbox(
        "Pilih Produk (SKU)",
        list(product_options.keys()),
        help="Bandingkan kedua produk sekaligus atau fokus ke satu SKU tertentu.",
    )
    selected_pid = product_options[selected_prod_label]

    skin_options = ["Semua"] + sorted(df["primary_skin_type"].dropna().unique().tolist())
    selected_skin = st.sidebar.selectbox(
        "Tipe Kulit Utama",
        skin_options,
        help="Tipe kulit dominan yang tercantum pada profil pengulas.",
    )

    dur_options = ["Semua"] + [d for d in DURATION_ORDER if d in df["duration_of_used"].dropna().unique()]
    selected_dur = st.sidebar.selectbox(
        "Lama Pemakaian",
        dur_options,
        help="Berguna untuk membedakan reaksi awal (<1 minggu) vs masalah jangka panjang.",
    )

    st.sidebar.divider()
    st.sidebar.markdown("**Ringkasan Model ABSA**")
    st.sidebar.caption(
        "Model klasifikasi biner mendeteksi ulasan **≤3 bintang** (*Perlu Perhatian*) "
        "vs **≥4 bintang** (*Positif*)."
    )
    aspects_metrics = metrics.get("aspects", {})
    if aspects_metrics:
        for idx, (asp, m) in enumerate(aspects_metrics.items()):
            alt_cls = "model-card model-card-alt" if idx % 2 == 1 else "model-card"
            st.sidebar.markdown(
                f"""
                <div class="{alt_cls}">
                    <strong style="color:{COSRX_BLACK};">{asp}</strong><br/>
                    <span style="color:{COSRX_MUTED};">
                        F1: <b>{m.get('macro_f1', 0):.3f}</b> ·
                        Recall: <b>{m.get('attention_recall', 0):.3f}</b> ·
                        PR-AUC: <b>{m.get('pr_auc', 0):.3f}</b>
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.sidebar.caption("Detail arti metrik ada di **Tab 3 → Panduan Metrik**.")
    else:
        st.sidebar.info("Metrik model belum tersedia di `models/metrics.json`.")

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
    """Tab 1: Weakness Matrix, demographic breakdown, hidden complaints, & priority cards."""
    st.subheader("Weakness Matrix — Peta Kekuatan & Kelemahan Produk")
    st.markdown(
        """
        <div class="tab-intro">
            <strong>Apa yang ditampilkan di tab ini?</strong><br/>
            <span>
                Perbandingan performa <strong>Advanced Snail 92</strong> dan <strong>Aloe Soothing Sun Cream</strong>
                pada 4 aspek penilaian resmi Sociolla (<em>effectiveness</em>, <em>packaging</em>, <em>texture</em>,
                dan <em>value_for_money</em>), termasuk ulasan positif yang diam-diam menyelipkan keluhan
                (<em>hidden complaints</em>). Gunakan filter di sidebar kiri untuk melihat pola pada tipe kulit
                atau durasi pemakaian tertentu.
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
        st.warning("Tidak ada data untuk kombinasi filter ini. Coba ubah pilihan tipe kulit atau lama pemakaian.")
        return

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.metric(
        "Total Ulasan",
        f"{len(filtered):,}",
        help="Jumlah ulasan bersih yang sesuai dengan filter sidebar saat ini.",
    )
    k2.metric(
        "Rata-Rata Bintang",
        f"{filtered['star_avg'].mean():.2f} / 5",
        help="Rata-rata skor dari 4 aspek penilaian (mengabaikan nilai kosong).",
    )
    k3.metric(
        "Rekomendasi (Yes)",
        f"{(filtered['is_recommended'] == 'yes').mean() * 100:.1f}%",
        help="Persentase pengguna yang menyatakan bersedia merekomendasikan produk ini.",
    )
    hc_summary, hc_df = extract_hidden_complaints(filtered)
    hc_total = int(hc_summary["hidden_complaints"].sum()) if not hc_summary.empty else 0
    k4.metric(
        "Hidden Complaints",
        f"{hc_total:,}",
        help="Ulasan positif ketat (≥4 bintang & recommended) yang tetap memuat kata masalah skincare nyata.",
    )

    st.markdown("")
    matrix_df = build_weakness_matrix(filtered)
    col1, col2 = st.columns(2, gap="large")
    with col1:
        fig_mean = px.bar(
            matrix_df,
            x="aspect",
            y="mean_star",
            color="product_short",
            barmode="group",
            title="Rata-Rata Skor Bintang per Aspek (Makin Tinggi Makin Baik)",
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
            style_plotly_fig(fig_mean, y_title="Skor Rata-Rata", x_title="Aspek Penilaian"),
            use_container_width=True,
        )

    with col2:
        max_pct = float(matrix_df["pct_le_2"].max()) if not matrix_df.empty else 2.5
        fig_pct = px.bar(
            matrix_df,
            x="aspect",
            y="pct_le_2",
            color="product_short",
            barmode="group",
            title="Proporsi Ulasan ≤ 2 Bintang per Aspek (Makin Tinggi Makin Kritis)",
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
            style_plotly_fig(fig_pct, y_title="% Ulasan ≤ 2 Bintang", x_title="Aspek Penilaian"),
            use_container_width=True,
        )

    with st.expander("Lihat Tabel Angka Lengkap Weakness Matrix"):
        st.caption(
            "Tabel ini merangkum rata-rata skor (`mean_star`), jumlah & persentase ulasan bintang rendah (`<=2`), "
            "serta total sampel pada tiap kombinasi produk dan aspek."
        )
        st.dataframe(matrix_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Breakdown Berdasarkan Profil Pengguna")
    st.caption(
        "Membantu tim produk mengetahui apakah kelemahan tertentu lebih terasa pada tipe kulit tertentu "
        "atau baru muncul setelah pemakaian jangka panjang."
    )
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Per Tipe Kulit Utama**")
        st.dataframe(breakdown_by_skin_type(filtered), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Per Lama Pemakaian**")
        st.dataframe(breakdown_by_duration(filtered), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Hidden Complaints (Keluhan Tersembunyi di Ulasan Positif)")
    st.caption(
        "Rata-rata rating tinggi sering menutupi masukan perbaikan kecil dari pembeli setia. "
        "Kriteria deteksi di bawah memakai **3 syarat ketat** agar hasilnya akurat."
    )
    with st.expander("Bagaimana cara sistem menyaring Hidden Complaints?"):
        st.markdown(
            """
1. **Ulasan positif ketat:** Semua aspek bernilai **≥ 4 bintang** dan `is_recommended = yes`.
2. **Sinyal kontras + masalah nyata:** Mengandung kata pembanding (*tapi, minus, sayang, agak, kurang*)
   yang diikuti kata keluhan skincare konkret (*lengket, berminyak, white cast, mahal, jar, higienis*, dll.).
3. **Negation guard:** Menyaring kalimat penyangkalan positif (seperti *"tidak lengket"* atau *"ga bikin breakout"*)
   agar tidak salah dihitung sebagai keluhan.
            """
        )
    st.dataframe(hc_summary, use_container_width=True, hide_index=True)
    if not hc_df.empty:
        with st.expander("Lihat 10 Contoh Ulasan Hidden Complaints"):
            sample_hc = hc_df[["product_name", "primary_skin_type", "is_repurchase", "details"]].head(10)
            st.dataframe(sample_hc, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Kartu Rekomendasi Prioritas")
    st.caption(
        "Ringkasan otomatis aspek yang paling mendesak diperbaiki beserta frasa keluhan yang paling sering muncul."
    )
    recs = generate_priority_recommendations(filtered, phrases_df)
    rec_cols = st.columns(max(1, len(recs)), gap="large")
    for col_ui, rec in zip(rec_cols, recs):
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
                    <div style="font-size:0.9rem;color:{COSRX_BLACK};line-height:1.6;">
                        <strong>Aspek terlemah:</strong> <code>{rec['weakest_aspect']}</code>
                        (skor <b>{rec['weakest_mean_star']:.2f}</b> · <b>{rec['weakest_pct_le_2']:.2f}%</b> ≤2 bintang)<br/>
                        <strong>Hidden complaints:</strong> <b>{rec['hidden_complaint_pct']:.2f}%</b> dari ulasan positif ketat
                    </div>
                    <div style="margin-top:0.65rem;">
                        <div style="font-size:0.78rem;color:{COSRX_MUTED};font-weight:600;">
                            Frasa keluhan dominan:
                        </div>
                        {phrases_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_tab_live_replay(df: pd.DataFrame, filters: dict) -> None:
    """Tab 2: Live Replay Monitor with @st.fragment streaming simulation & Issue Spike Alert."""
    st.subheader("Live Replay Monitor & Issue Spike Alert")
    st.markdown(
        """
        <div class="tab-intro">
            <strong>Apa yang ditampilkan di tab ini?</strong><br/>
            <span>
                Simulasi pemantauan ulasan masuk secara kronologis (berdasarkan tanggal <code>created_at</code>)
                untuk mendeteksi <strong>lonjakan keluhan tidak wajar</strong> (<em>issue spike</em>).
                Aktifkan toggle streaming agar grafik dan status peringatan diperbarui otomatis setiap 2 detik
                tanpa memuat ulang seluruh halaman.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pid = filters["product_id"] or 6383
    prod_df = df[df["product_id"] == pid].sort_values("created_at").reset_index(drop=True)
    prod_label = SHORT_PRODUCT_MAP.get(pid, str(pid))

    if prod_df.empty:
        st.warning("Data ulasan tidak tersedia untuk produk ini.")
        return

    if filters["product_id"] is None:
        st.caption(
            f"Filter produk sedang di **Semua Produk**, sehingga replay menampilkan **{prod_label}** terlebih dahulu. "
            "Pilih SKU di sidebar untuk mengganti."
        )

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 1], gap="medium")
    with c_ctrl1:
        is_streaming = st.toggle(
            "Aktifkan Simulasi Streaming Otomatis",
            value=False,
            help="Menggunakan Streamlit @st.fragment sehingga hanya panel grafik & alert ini yang diperbarui tiap 2 detik.",
        )
    with c_ctrl2:
        step_size = st.selectbox(
            "Ulasan per tick",
            [100, 250, 500],
            index=1,
            help="Jumlah ulasan baru yang ditambahkan setiap siklus pembaruan streaming.",
        )
    with c_ctrl3:
        st.write("")
        if st.button("Reset Replay", use_container_width=True):
            st.session_state[f"replay_idx_{pid}"] = min(600, len(prod_df))

    with st.expander("Bagaimana status Aman / Waspada / Lonjakan dihitung?"):
        st.markdown(
            """
Sistem menghitung **rasio keluhan bulanan** untuk setiap aspek lalu membandingkannya dengan
*rolling baseline* **6 bulan sebelumnya**:
- **🟢 Aman:** Rasio keluhan masih dalam batas normal historis.
- **🟡 Waspada:** Rasio keluhan mulai meningkat signifikan di atas rata-rata normal.
- **🔴 Lonjakan:** Rasio keluhan melonjak tajam melewati ambang *spike* (*rolling threshold / z-score*)
  sehingga tim produk perlu segera meninjau ulasan bukti di bawah.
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
            f"Jumlah ulasan terproses — {prod_label}",
            min_value=min(200, len(prod_df)),
            max_value=len(prod_df),
            value=min(st.session_state[state_key], len(prod_df)),
            step=50,
            key=f"slider_{pid}",
            help="Geser manual untuk melompat ke periode historis tertentu.",
        )
        st.session_state[state_key] = current_n

        replay_slice = prod_df.iloc[:current_n].copy()
        ts_df = compute_rolling_aspect_spikes(replay_slice, product_id=pid, freq="M")
        alert = evaluate_spike_alert(replay_slice, product_id=pid, freq="M")

        status_text = str(alert["status"])
        strip_cls = "alert-strip"
        strip_note = "Rasio keluhan masih stabil dibanding pola 6 bulan sebelumnya."
        if "Lonjakan" in status_text or "Spike" in status_text:
            strip_cls = "alert-strip alert-strip-spike"
            strip_note = "Perlu investigasi segera: keluhan melampaui batas normal historis pada periode terbaru."
        elif "Waspada" in status_text or "Warning" in status_text:
            strip_cls = "alert-strip alert-strip-warn"
            strip_note = "Tren keluhan mulai naik — pantau ulasan terbaru pada aspek pemicu di bawah."

        st.markdown(
            f'<div class="{strip_cls}"><strong>Status Terkini: {status_text}</strong> — {strip_note}</div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Status Alert", status_text)
        m2.metric("Periode Terbaru", str(alert["period"]))
        m3.metric("Aspek Pemicu", str(alert["trigger_aspect"]))
        m4.metric(
            "Rasio Keluhan",
            f"{alert['complaint_ratio'] * 100:.2f}%",
            help="Persentase ulasan bermasalah pada periode terbaru dibanding baseline historis.",
        )

        st.markdown("")
        if not ts_df.empty:
            fig_ts = px.line(
                ts_df,
                x="period",
                y="complaint_ratio",
                color="aspect",
                title=f"Tren Rasio Keluhan Bulanan — {prod_label} ({current_n:,} / {len(prod_df):,} ulasan)",
                color_discrete_map=ASPECT_COLOR_MAP,
                markers=True,
            )
            fig_ts.update_yaxes(tickformat=".1%")
            st.plotly_chart(
                style_plotly_fig(fig_ts, y_title="Rasio Keluhan", x_title="Periode (Bulan)"),
                use_container_width=True,
            )

        if alert["evidence_reviews"]:
            st.markdown("**Contoh Ulasan Bukti Pemicu**")
            st.caption(
                "Potongan ulasan asli pada periode yang memicu peringatan agar tim bisa langsung membaca akar masalahnya."
            )
            st.dataframe(pd.DataFrame(alert["evidence_reviews"]), use_container_width=True, hide_index=True)

    _live_monitor_fragment()


def render_tab_review_analyzer(models: dict, metrics: dict) -> None:
    """Tab 3: Single Review & Batch CSV ABSA Analyzer."""
    st.subheader("Review Analyzer — Prediksi Otomatis Sentimen per Aspek")
    st.markdown(
        """
        <div class="tab-intro">
            <strong>Apa yang ditampilkan di tab ini?</strong><br/>
            <span>
                Alat uji cepat untuk menganalisis ulasan baru (Bahasa Indonesia maupun campuran Inggris)
                atau sekumpulan ulasan lewat file CSV. Model <em>Aspect-Based Sentiment Analysis</em> (ABSA)
                akan menilai 4 aspek sekaligus ke dalam 2 kelas: <strong>Perlu Perhatian</strong>
                (estimasi ≤3 bintang) atau <strong>Positif</strong> (estimasi ≥4 bintang).
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_text = st.text_area(
        "Masukkan 1 teks ulasan produk COSRX:",
        value="Melembapkan banget tapi packaging jar kurang higienis karena tidak ada spatula dan agak mahal.",
        height=115,
        help="Model sudah dinormalisasi untuk istilah slang Indonesia dan istilah skincare Inggris seperti white cast, breakout, atau jar.",
    )

    if st.button("Analisis Sentimen Aspek", type="primary"):
        if not sample_text.strip():
            st.warning("Teks ulasan tidak boleh kosong.")
        elif not models:
            st.error("Model ABSA belum dimuat. Jalankan `python -m src.absa` terlebih dahulu.")
        else:
            preds = predict_aspects([sample_text], models)
            st.markdown("**Hasil Prediksi per Aspek**")
            st.dataframe(preds, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Analisis Batch via Upload CSV (Opsional)")
    st.caption(
        "Unggah file `.csv` yang memiliki kolom bernama **`details`** berisi teks ulasan. "
        "Demi kecepatan demo, sistem memproses maksimal **100 baris pertama**."
    )
    uploaded = st.file_uploader("Upload file CSV dengan kolom `details`", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        if "details" not in batch_df.columns:
            st.error("File CSV harus memiliki kolom `details`.")
        elif not models:
            st.error("Model ABSA belum tersedia.")
        else:
            subset = batch_df.head(100).copy()
            batch_preds = predict_aspects(subset["details"], models)
            combined = pd.concat([subset[["details"]].reset_index(drop=True), batch_preds], axis=1)
            st.success(f"Berhasil menganalisis {len(combined):,} ulasan.")
            st.dataframe(combined, use_container_width=True, hide_index=True)

    aspects_metrics = metrics.get("aspects", {})
    if aspects_metrics:
        st.divider()
        st.markdown("### Evaluasi Performa Model (Transparan & Dinamis)")
        st.caption("Seluruh angka di bawah dibaca langsung dari `models/metrics.json` (tanpa angka *hardcode*).")
        metrics_rows = [
            {
                "aspect": asp,
                "macro_f1": round(m.get("macro_f1", 0), 4),
                "attention_precision": round(m.get("attention_precision", 0), 4),
                "attention_recall": round(m.get("attention_recall", 0), 4),
                "attention_f2": round(m.get("attention_f2", 0), 4),
                "pr_auc": round(m.get("pr_auc", 0), 4),
                "n_test": m.get("n_test"),
            }
            for asp, m in aspects_metrics.items()
        ]
        st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)

        with st.expander("Panduan Membaca Metrik Evaluasi (Untuk Non-Teknis & Teknis)"):
            st.markdown(
                """
Karena mayoritas ulasan di Sociolla bernilai positif (≥4 bintang), metrik *Accuracy* biasa
bisa menyesatkan. Karena itu sistem ini menampilkan metrik yang lebih jujur:
- **`macro_f1`:** Keseimbangan performa model antara kelas *Positif* dan *Perlu Perhatian*.
- **`attention_recall` (Recall kelas ≤3 bintang):** Seberapa banyak keluhan asli yang **berhasil tertangkap** model.
- **`attention_precision`:** Dari ulasan yang ditandai *Perlu Perhatian*, berapa persen yang benar-benar keluhan asli.
- **`attention_f2` (F2-Score):** Gabungan Precision & Recall yang memberi bobot lebih besar ke *Recall* (cocok untuk sistem peringatan dini agar keluhan jarang terlewat).
- **`pr_auc`:** Kualitas pemisahan kelas minoritas (*Perlu Perhatian*) pada berbagai ambang probabilitas.
- **`n_test`:** Jumlah data uji yang tidak pernah dilihat model saat pelatihan.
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
            <div class="hero-badge">Product Quality · NLP · ABSA</div>
            <h1 class="hero-title">COSRX Feedback Pulse</h1>
            <p class="hero-subtitle">
                Dasbor pemantauan kualitas & kelemahan produk skincare COSRX berbasis
                <strong>Aspect-Based Sentiment Analysis (ABSA)</strong> dan <strong>Spike Detection</strong>
                dari ulasan konsumen Sociolla.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filters = render_sidebar(df, metrics)

    tab1, tab2, tab3 = st.tabs([
        "📊 Weakness Matrix",
        "⚡ Live Replay Monitor",
        "🔎 Review Analyzer",
    ])
    with tab1:
        render_tab_weakness_matrix(df, phrases_df, filters)
    with tab2:
        render_tab_live_replay(df, filters)
    with tab3:
        render_tab_review_analyzer(models, metrics)


if __name__ == "__main__":
    main()