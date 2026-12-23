# =====================================================================
# Professional AI Analytics Dashboard
# Deteksi Stance Pemanfaatan AI dalam Pembelajaran menggunakan mBERT
# Jalankan: streamlit run app.py
# =====================================================================

import html
import os
import re
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import snapshot_download

# ---------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------
TARGET = "Pemanfaatan Artificial Intelligence dalam Pembelajaran"
MAX_LENGTH = 128

# Urutan ID keluaran model berdasarkan config.json model_mbert_stance:
# ID 0 = Pro, ID 1 = Kontra, ID 2 = Netral.
# Jangan mengubah urutan ini tanpa melatih ulang model.
ID_TO_LABEL = {0: "Pro", 1: "Kontra", 2: "Netral"}
LABEL_TO_ID = {v: k for k, v in ID_TO_LABEL.items()}
MODEL_CLASS_ORDER = ["Pro", "Kontra", "Netral"]
# Urutan tampilan dashboard.
DISPLAY_ORDER = ["Pro", "Kontra", "Netral"]

LABEL_COLORS = {
    "Pro": "#16845b",
    "Kontra": "#d0444b",
    "Netral": "#64748b",
}
ACCENT = "#2457a7"
FOLDER_LOKAL = Path(__file__).parent / "model_mbert_stance"
REPO_HF = "kyyaa/stance-mbert-model"
HAS_LOCAL_WEIGHTS = (
    (FOLDER_LOKAL / "model.safetensors").exists()
    or (FOLDER_LOKAL / "pytorch_model.bin").exists()
)
DEFAULT_MODEL = str(FOLDER_LOKAL) if HAS_LOCAL_WEIGHTS else REPO_HF
FOLDER_DATA = Path(__file__).parent / "data_hasil"

PENJELASAN = {
    "Pro": "Komentar cenderung mendukung pemanfaatan AI dalam pembelajaran.",
    "Kontra": "Komentar cenderung menolak atau mengkhawatirkan dampak AI dalam pembelajaran.",
    "Netral": "Komentar tidak menunjukkan sikap yang jelas terhadap pemanfaatan AI dalam pembelajaran.",
}

DATA_FILES = [
    "dataset_label_final.csv",
    "dataset_split_mbert.csv",
    "hasil_evaluasi_uji.csv",
    "riwayat_pelatihan.csv",
    "shap_kata_per_kelas.csv",
]

st.set_page_config(
    page_title="Stance Analytics | AI in Education",
    page_icon="SA",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# DESIGN SYSTEM / CSS
# ---------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --navy: #14233b;
  --blue: #2457a7;
  --blue-soft: #edf3fc;
  --ink: #182538;
  --muted: #68778b;
  --line: #e5eaf1;
  --surface: #ffffff;
  --canvas: #f5f7fb;
}
html, body, [class*="css"] {
  font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(245,247,251,.92); }
[data-testid="stMainBlockContainer"] {
  max-width: 1500px;
  padding-top: 1.7rem;
  padding-bottom: 3rem;
}
.block-container { padding-left: clamp(1rem, 3vw, 2.4rem); padding-right: clamp(1rem, 3vw, 2.4rem); }
h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
h1 { font-size: clamp(1.55rem, 2.4vw, 2.15rem) !important; font-weight: 800 !important; }
h2 { font-size: 1.25rem !important; font-weight: 750 !important; }
h3 { font-size: 1.02rem !important; font-weight: 700 !important; }
p, label, li { color: #344256; }
[data-testid="stSidebar"] {
  background: #14233b;
  border-right: 1px solid #263751;
}
[data-testid="stSidebar"] > div { background: #14233b; }
[data-testid="stSidebar"] * { color: #e7edf6; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #bdc9d9; }
[data-testid="stSidebar"] hr { border-color: #34445d; }
[data-testid="stSidebar"] .stRadio > label {
  color: #aebbd0 !important; font-size: .73rem; font-weight: 700;
  text-transform: uppercase; letter-spacing: .09em;
}
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 7px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  background: transparent; border: 1px solid transparent; border-radius: 9px;
  padding: 10px 12px; margin: 0; transition: .15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: #20334f; border-color: #344b6c;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: #294b7b; border-color: #4772ad;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
  color: #f7f9fc !important; font-weight: 650; font-size: .88rem;
}
.brand-lockup {
  display:flex; align-items:center; gap:11px; padding: 7px 2px 23px;
}
.brand-mark {
  display:flex; align-items:center; justify-content:center; width:38px; height:38px;
  border-radius:11px; background:#2c5a9e; color:white; font-weight:800; font-size:14px;
}
.brand-name { color:#fff; font-size:1rem; font-weight:800; line-height:1.2; }
.brand-caption { color:#9fb0c8; font-size:.69rem; margin-top:3px; }
.sidebar-section {
  color:#8497b2; font-size:.68rem; font-weight:800; letter-spacing:.12em;
  text-transform:uppercase; margin:12px 0 8px;
}
.sidebar-note {
  background:#1c304c; border:1px solid #2b4261; border-radius:10px;
  padding:12px; color:#c4d0e0; font-size:.76rem; line-height:1.55;
}
.page-heading { margin-bottom: 1.2rem; }
.eyebrow {
  color:var(--blue); text-transform:uppercase; letter-spacing:.12em;
  font-size:.68rem; font-weight:800; margin-bottom:5px;
}
.page-subtitle { color:var(--muted); font-size:.9rem; margin-top:-8px; }
.stat-card {
  background:var(--surface); border:1px solid var(--line); border-radius:13px;
  padding:16px 17px; min-height:116px; height:100%;
  box-shadow:0 2px 8px rgba(20,35,59,.035);
}
.stat-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.stat-label { color:#66758a; font-size:.76rem; font-weight:650; }
.stat-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.stat-value { color:#17263c; font-size:1.7rem; font-weight:800; letter-spacing:-.04em; margin:9px 0 2px; line-height:1.1; }
.stat-sub { color:#8793a3; font-size:.7rem; line-height:1.35; }
.panel {
  background:#fff; border:1px solid var(--line); border-radius:13px;
  padding:17px 18px; margin: 0 0 15px;
  box-shadow:0 2px 8px rgba(20,35,59,.025);
}
.panel-heading { color:#1b2a40; font-size:.91rem; font-weight:750; margin-bottom:3px; }
.panel-caption { color:#8290a2; font-size:.74rem; margin-bottom:12px; }
.result-hero {
  border:1px solid var(--line); border-left:5px solid var(--result-color);
  background:#fff; border-radius:13px; padding:19px 20px; margin:12px 0 16px;
  box-shadow:0 3px 12px rgba(20,35,59,.04);
}
.result-label { color:var(--result-color); font-size:1.65rem; font-weight:850; margin:3px 0; }
.result-meta { color:#718096; font-size:.78rem; }
.prob-row { display:grid; grid-template-columns:72px 1fr 54px; gap:10px; align-items:center; margin:12px 0; font-size:.8rem; }
.prob-track { height:9px; background:#edf1f6; border-radius:20px; overflow:hidden; }
.prob-fill { height:100%; border-radius:20px; }
.soft-note {
  padding:11px 13px; background:#f1f5fb; border:1px solid #e1e9f4;
  border-radius:9px; color:#52647c; font-size:.78rem; line-height:1.5;
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
  border:1px solid var(--line); border-radius:9px; overflow:hidden;
}
.stButton > button, .stDownloadButton > button {
  border-radius:9px; min-height:42px; font-weight:700;
}
.stButton > button[kind="primary"] {
  background:#2457a7; border:1px solid #2457a7; color:#fff;
}
.stButton > button[kind="primary"]:hover { background:#1c478b; border-color:#1c478b; }
input, textarea, [data-baseweb="select"] > div { border-radius:8px !important; }
[data-testid="stMetric"] {
  background:#fff; border:1px solid var(--line); border-radius:11px; padding:12px;
}
[data-testid="stTabs"] [role="tablist"] { gap:5px; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button[role="tab"] {
  padding:10px 13px; font-size:.8rem; font-weight:650;
}
[data-testid="stAlert"] { border-radius:9px; }
hr { border-color:var(--line); }
.small-muted { color:#8290a2; font-size:.73rem; }
@media (max-width: 768px) {
  [data-testid="stMainBlockContainer"] { padding:1rem .75rem 2rem; }
  .block-container { padding-left:.75rem; padding-right:.75rem; }
  .stat-card { min-height:98px; padding:13px; }
  .stat-value { font-size:1.4rem; }
  .panel { padding:13px; }
  .result-hero { padding:15px; }
  .prob-row { grid-template-columns:58px 1fr 48px; gap:7px; }
  [data-testid="stSidebar"] { min-width:min(88vw, 320px); }
  .stButton > button, .stDownloadButton > button { width:100%; }
  [data-testid="stTabs"] [role="tablist"] { overflow-x:auto; }
  [data-testid="stTabs"] button[role="tab"] { white-space:nowrap; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# UTILITAS TAMPILAN
# ---------------------------------------------------------------------
def render_stat(label, value, sub="", color=ACCENT):
    return f"""
    <div class="stat-card">
      <div class="stat-top">
        <div class="stat-label">{html.escape(str(label))}</div>
        <span class="stat-dot" style="background:{color}"></span>
      </div>
      <div class="stat-value">{html.escape(str(value))}</div>
      <div class="stat-sub">{html.escape(str(sub))}</div>
    </div>
    """


def panel_open(title, caption=""):
    st.markdown(
        f'<div class="panel"><div class="panel-heading">{html.escape(title)}</div>'
        + (f'<div class="panel-caption">{html.escape(caption)}</div>' if caption else ""),
        unsafe_allow_html=True,
    )


def panel_close():
    st.markdown("</div>", unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="page-heading">
          <div class="eyebrow">{html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1>
          <div class="page-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def bersihkan_teks(teks):
    if teks is None or (isinstance(teks, float) and np.isnan(teks)):
        return ""
    t = str(teks)
    t = re.sub(r"</?(?:br|a|b|i|u|s|em|strong|span)\b[^>]*>", " ", t, flags=re.I)
    t = unicodedata.normalize("NFKC", html.unescape(t))
    t = t.replace("’", "'").replace("‘", "'").replace("\u200b", "").replace("\ufeff", "")
    t = re.sub(r"(?:https?://|www\.)\S+", " ", t, flags=re.I)
    t = re.sub(r"(?<!\w)@[\w\-]+(?:\.[\w\-]+)*", " ", t)
    for kata in ["tidak", "bukan", "no", "not", "never", "gak", "nggak", "enggak", "jangan"]:
        t = re.sub(rf"\b({kata}){kata[-1]}+\b", r"\1", t, flags=re.I)
    t = re.sub(r"([^\W\d_])\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


@st.cache_data(show_spinner=False)
def baca_csv_lokal(path):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, keep_default_na=False, na_values=[""])
        except UnicodeDecodeError:
            continue
    return None


def muat(nama):
    path = FOLDER_DATA / nama
    if path.exists():
        return baca_csv_lokal(str(path))
    uploaded = st.session_state.get("unggah_data", {}).get(nama)
    if uploaded is not None:
        try:
            uploaded.seek(0)
            return pd.read_csv(uploaded, dtype=str, keep_default_na=False, na_values=[""])
        except Exception:
            return None
    return None


def grafik_batang(seri, judul, ukuran=(6, 3.2)):
    seri = seri.reindex([k for k in DISPLAY_ORDER if k in seri.index]).fillna(0)
    fig, ax = plt.subplots(figsize=ukuran)
    vals = seri.values.astype(float)
    colors = [LABEL_COLORS[k] for k in seri.index]
    ax.bar(seri.index, vals, color=colors, width=.56)
    for i, value in enumerate(vals):
        ax.text(i, value, f"{int(value):,}", ha="center", va="bottom", fontsize=9, color="#344256")
    ax.set_title(judul, fontsize=10, fontweight="bold", color="#1b2a40", loc="left", pad=13)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#dfe5ed")
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", colors="#526176", labelsize=9)
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")
    if len(vals) and max(vals) > 0:
        ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    return fig


def tutup_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------
# MODEL mBERT DAN PEMETAAN KELAS
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat tokenizer dan model mBERT...")
def muat_model(folder):
    folder_path = Path(folder)
    has_weights = (
        (folder_path / "config.json").exists()
        and (
            (folder_path / "model.safetensors").exists()
            or (folder_path / "pytorch_model.bin").exists()
        )
    )
    model_source = folder if has_weights else snapshot_download(repo_id=folder, max_workers=1)
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source)
    model.eval()

    # Penelitian menetapkan ID 0=Pro, ID 1=Netral, ID 2=Kontra.
    # Validasi konfigurasi agar probabilitas tidak diam-diam tertukar.
    if int(model.config.num_labels) != 3:
        raise ValueError(
            f"Model memiliki {model.config.num_labels} kelas, sedangkan aplikasi membutuhkan 3 kelas."
        )

    config_map = getattr(model.config, "id2label", {}) or {}
    normalized_map = {}
    for idx in range(3):
        raw = config_map.get(idx, config_map.get(str(idx), ""))
        raw = str(raw).strip().lower()
        aliases = {
            "pro": "Pro", "label_0": "Pro", "positive": "Pro",
            "netral": "Netral", "neutral": "Netral", "label_2": "Netral",
            "kontra": "Kontra", "negative": "Kontra", "label_1": "Kontra",
        }
        normalized_map[idx] = aliases.get(raw, ID_TO_LABEL[idx])

    # Jika config menyimpan nama label eksplisit yang bertentangan dengan
    # urutan kelas yang benar-benar digunakan model, hentikan proses daripada
    # menampilkan probabilitas dengan nama kelas yang salah.
    explicit_names = [
        str(config_map.get(i, config_map.get(str(i), ""))).strip().lower()
        for i in range(3)
    ]
    known = {"pro", "netral", "kontra", "positive", "neutral", "negative"}
    if all(name in known for name in explicit_names):
        if [normalized_map[i] for i in range(3)] != MODEL_CLASS_ORDER:
            raise ValueError(
                "Pemetaan label pada config model tidak sesuai penelitian. "
                "Diperlukan ID 0=Pro, ID 1=Netral, ID 2=Kontra."
            )

    return tokenizer, model, MODEL_CLASS_ORDER


def prediksi_probabilitas(daftar_teks, tokenizer, model, ukuran_batch=16):
    teks = [str(item) for item in daftar_teks]
    hasil = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(teks), ukuran_batch):
            batch = teks[start:start + ukuran_batch]
            encoded = tokenizer(
                [TARGET] * len(batch),
                batch,
                truncation="only_second",
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits.float()
            hasil.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not hasil:
        return np.empty((0, 3))
    return np.vstack(hasil)


def hitung_shap(teks, tokenizer, model, max_evals, kelas_model):
    import shap
    masker = shap.maskers.Text(r"\W+")
    penjelas = shap.Explainer(
        lambda batch_text: prediksi_probabilitas(batch_text, tokenizer, model),
        masker,
        output_names=kelas_model,
    )
    return penjelas([teks], max_evals=max_evals, batch_size=16)[0]


def sorot_html(kata, nilai):
    skala = max(float(np.abs(nilai).max()), 1e-9)
    potongan = []
    for token, value in zip(kata, nilai):
        escaped = html.escape(str(token))
        if not str(token).strip():
            potongan.append(escaped)
            continue
        alpha = min(abs(float(value)) / skala, 1.0) * .62 + .08
        # Nilai positif mendorong kelas terpilih; negatif menjauhkan.
        color = f"rgba(22,132,91,{alpha:.2f})" if value > 0 else f"rgba(208,68,75,{alpha:.2f})"
        potongan.append(
            f"<span style='background:{color};padding:2px 4px;border-radius:4px' "
            f"title='{float(value):+.4f}'>{escaped}</span>"
        )
    return "<div style='line-height:2.35;font-size:.95rem'>" + "".join(potongan) + "</div>"


def render_probabilities(prob, class_order):
    for idx, label in enumerate(class_order):
        value = float(prob[idx]) * 100
        st.markdown(
            f"""
            <div class="prob-row">
              <span style="font-weight:650;color:#45546a">{label}</span>
              <div class="prob-track">
                <div class="prob-fill" style="width:{value:.3f}%;background:{LABEL_COLORS[label]}"></div>
              </div>
              <span style="text-align:right;font-weight:750;color:#26364d">{value:.1f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# STATE DAN SIDEBAR: SATU SUMBER STATE NAVIGASI
# ---------------------------------------------------------------------
if "halaman_aktif" not in st.session_state:
    st.session_state.halaman_aktif = "Dashboard Data"
if "unggah_data" not in st.session_state:
    st.session_state.unggah_data = {}
if "hasil_analisis_satu" not in st.session_state:
    st.session_state.hasil_analisis_satu = None
if "hasil_prediksi_csv" not in st.session_state:
    st.session_state.hasil_prediksi_csv = None

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-mark">AI</div>
          <div>
            <div class="brand-name">Stance Analytics</div>
            <div class="brand-caption">mBERT · AI in Education</div>
          </div>
        </div>
        <div class="sidebar-section">Workspace</div>
        """,
        unsafe_allow_html=True,
    )
    st.radio(
        "Navigasi",
        ["Dashboard Data", "Uji Komentar Baru"],
        key="halaman_aktif",
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown('<div class="sidebar-section">Tentang klasifikasi</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-note">
          <b style="color:#fff">Pro</b> · Mendukung penggunaan AI dalam pembelajaran<br><br>
          <b style="color:#fff">Kontra</b> · Menolak atau mengkhawatirkan dampaknya<br><br>
          <b style="color:#fff">Netral</b> · Tidak menunjukkan sikap yang jelas
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Analisis stance, bukan analisis sentimen.")
    st.markdown("---")
    st.markdown('<div class="sidebar-section">Sumber data dashboard</div>', unsafe_allow_html=True)
    with st.expander("Unggah file CSV", expanded=False):
        st.caption("Unggah hanya file yang belum tersedia di folder data_hasil.")
        for filename in DATA_FILES:
            if not (FOLDER_DATA / filename).exists():
                uploaded = st.file_uploader(
                    filename,
                    type=["csv"],
                    key=f"upload_{filename}",
                )
                if uploaded is not None:
                    st.session_state.unggah_data[filename] = uploaded
    st.markdown(
        '<div class="small-muted">Model: kyyaa/stance-mbert-model</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# HALAMAN DASHBOARD DATA
# ---------------------------------------------------------------------
if st.session_state.halaman_aktif == "Dashboard Data":
    page_header(
        "Overview / Dataset",
        "Dashboard Data",
        "Ringkasan dataset berlabel, pembagian data, dan performa model deteksi stance.",
    )

    data = muat("dataset_label_final.csv")
    if data is None:
        st.warning(
            f"File `dataset_label_final.csv` belum ditemukan. Simpan file di folder "
            f"`{FOLDER_DATA.name}/` di sebelah app.py atau unggah melalui sidebar."
        )
        st.stop()

    required = {"label_final", "sumber_label"}
    missing = required - set(data.columns)
    if missing:
        st.error(
            "Kolom wajib tidak ditemukan pada dataset_label_final.csv: "
            + ", ".join(sorted(missing))
        )
        st.stop()

    data["label_final"] = data["label_final"].astype(str).str.strip()
    data["sumber_label"] = data["sumber_label"].astype(str).str.strip()
    total = len(data)
    manual = int((data["sumber_label"] == "Manual").sum())
    automatic = int((data["sumber_label"] == "Otomatis").sum())
    counts = data["label_final"].value_counts()
    count_pro = int(counts.get("Pro", 0))
    count_kontra = int(counts.get("Kontra", 0))
    count_netral = int(counts.get("Netral", 0))

    metrics = [
        ("Total komentar", f"{total:,}", "Seluruh data pada dataset", ACCENT),
        ("Pro", f"{count_pro:,}", f"{count_pro / max(total, 1) * 100:.1f}% dari total", LABEL_COLORS["Pro"]),
        ("Kontra", f"{count_kontra:,}", f"{count_kontra / max(total, 1) * 100:.1f}% dari total", LABEL_COLORS["Kontra"]),
        ("Netral", f"{count_netral:,}", f"{count_netral / max(total, 1) * 100:.1f}% dari total", LABEL_COLORS["Netral"]),
    ]
    cols = st.columns(4)
    for col, item in zip(cols, metrics):
        with col:
            st.markdown(render_stat(*item), unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    detail_cols = st.columns([1.35, 1])
    with detail_cols[0]:
        panel_open("Distribusi kelas stance", "Jumlah komentar berdasarkan label final.")
        fig = grafik_batang(data["label_final"].value_counts(), "Distribusi label final")
        tutup_fig(fig)
        panel_close()
    with detail_cols[1]:
        panel_open("Komposisi sumber label", "Perbandingan label manual dan otomatis.")
        source_counts = pd.Series({"Manual": manual, "Otomatis": automatic})
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.pie(
            source_counts.values,
            labels=source_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#2457a7", "#a9b8cc"],
            textprops={"fontsize": 9, "color": "#344256"},
            wedgeprops={"width": .42, "edgecolor": "white"},
        )
        ax.set_title("Sumber pelabelan", loc="left", fontsize=10, fontweight="bold", color="#1b2a40")
        fig.patch.set_facecolor("#fff")
        tutup_fig(fig)
        panel_close()

    tabs = st.tabs(
        ["Eksplorasi komentar", "Pembagian data", "Evaluasi model", "Riwayat pelatihan", "Analisis SHAP"]
    )

    # Tab eksplorasi
    with tabs[0]:
        left, right = st.columns([1, 1.5])
        with left:
            panel_open("Ringkasan dataset")
            summary = pd.DataFrame(
                {
                    "Informasi": ["Total komentar", "Label manual", "Label otomatis", "Jumlah Pro", "Jumlah Kontra", "Jumlah Netral"],
                    "Nilai": [total, manual, automatic, count_pro, count_kontra, count_netral],
                }
            )
            st.dataframe(summary, hide_index=True, use_container_width=True)
            panel_close()
        with right:
            panel_open("Distribusi label berdasarkan sumber")
            cross = pd.crosstab(data["sumber_label"], data["label_final"]).reindex(columns=DISPLAY_ORDER, fill_value=0)
            st.dataframe(cross, use_container_width=True)
            panel_close()

        panel_open("Telusuri komentar", "Filter label dan sumber, lalu cari kata pada teks komentar.")
        f1, f2, f3 = st.columns([1, 1, 1.5])
        selected_labels = f1.multiselect("Label final", DISPLAY_ORDER, default=DISPLAY_ORDER)
        selected_sources = f2.multiselect(
            "Sumber label",
            sorted(data["sumber_label"].dropna().unique().tolist()),
            default=sorted(data["sumber_label"].dropna().unique().tolist()),
        )
        search_text = f3.text_input("Cari dalam komentar", placeholder="Ketik kata kunci...")
        text_column = "Komentar" if "Komentar" in data.columns else (
            "teks_bersih" if "teks_bersih" in data.columns else None
        )
        filtered = data[
            data["label_final"].isin(selected_labels)
            & data["sumber_label"].isin(selected_sources)
        ].copy()
        if search_text and text_column:
            filtered = filtered[
                filtered[text_column].fillna("").astype(str).str.contains(
                    search_text, case=False, regex=False
                )
            ]
        st.caption(f"{len(filtered):,} komentar sesuai filter · Menampilkan maksimal 1.000 baris.")
        chosen_columns = [
            c for c in ["id_unik", text_column, "label_otomatis", "label_manual", "label_final", "sumber_label"]
            if c and c in filtered.columns
        ]
        if chosen_columns:
            st.dataframe(filtered[chosen_columns].head(1000), use_container_width=True, height=380)
            st.download_button(
                "Unduh hasil filter CSV",
                filtered[chosen_columns].to_csv(index=False).encode("utf-8-sig"),
                "komentar_terfilter.csv",
                "text/csv",
                key="download_filtered",
            )
        else:
            st.info("Kolom komentar tidak ditemukan pada dataset.")
        panel_close()

        if {"label_otomatis", "label_manual"}.issubset(data.columns):
            panel_open("Kesesuaian label otomatis dan manual")
            manually_reviewed = data[data["label_manual"].notna()]
            if not manually_reviewed.empty:
                agreement = (
                    manually_reviewed["label_otomatis"] == manually_reviewed["label_manual"]
                ).mean() * 100
                st.metric("Persentase kesesuaian", f"{agreement:.1f}%")
                st.caption(
                    f"Dihitung dari {len(manually_reviewed):,} komentar yang memiliki label manual. "
                    "Label otomatis merupakan weak label, bukan acuan evaluasi final."
                )
            else:
                st.info("Belum ada baris yang memiliki label manual.")
            panel_close()

    # Tab pembagian data
    with tabs[1]:
        panel_open("Pembagian dataset", "Rincian data latih, validasi, data latih tambahan, dan data uji independen.")
        split = muat("dataset_split_mbert.csv")
        if split is None or "bagian" not in split.columns:
            st.info("File `dataset_split_mbert.csv` belum tersedia atau tidak memiliki kolom `bagian`.")
        else:
            split_names = {
                "latih_manual": "Latih (manual)",
                "validasi_manual": "Validasi (manual)",
                "latih_otomatis": "Latih tambahan (otomatis)",
                "uji_independen": "Uji independen (manual)",
            }
            if "label_final" in split.columns:
                split_table = pd.crosstab(split["bagian"], split["label_final"]).reindex(
                    columns=DISPLAY_ORDER, fill_value=0
                )
                split_table["Total"] = split_table.sum(axis=1)
                split_table.index = [split_names.get(str(i), str(i)) for i in split_table.index]
                st.dataframe(split_table, use_container_width=True)
                st.bar_chart(split_table[["Total"]])
            else:
                st.warning("Kolom `label_final` tidak ditemukan pada file pembagian data.")
            st.markdown(
                '<div class="soft-note">Data uji independen berasal dari label manual dan tidak digunakan '
                'untuk pelatihan maupun pemilihan model.</div>',
                unsafe_allow_html=True,
            )
        panel_close()

    # Tab evaluasi model
    with tabs[2]:
        evaluation = muat("hasil_evaluasi_uji.csv")
        if evaluation is None:
            st.info("File `hasil_evaluasi_uji.csv` belum tersedia.")
        elif not {"label_manual", "prediksi_model"}.issubset(evaluation.columns):
            st.error("File evaluasi harus memiliki kolom `label_manual` dan `prediksi_model`.")
        else:
            from sklearn.metrics import (
                accuracy_score,
                classification_report,
                confusion_matrix,
                precision_recall_fscore_support,
            )
            y_true = evaluation["label_manual"].astype(str)
            y_pred = evaluation["prediksi_model"].astype(str)
            accuracy = accuracy_score(y_true, y_pred)
            precision, recall, macro_f1, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=DISPLAY_ORDER, average="macro", zero_division=0
            )
            eval_metrics = [
                ("Data uji", f"{len(evaluation):,}", "Sampel evaluasi independen", ACCENT),
                ("Accuracy", f"{accuracy * 100:.2f}%", "Akurasi keseluruhan", "#2457a7"),
                ("Macro precision", f"{precision:.3f}", "Rata-rata antar kelas", "#0d9488"),
                ("Macro recall", f"{recall:.3f}", "Rata-rata antar kelas", "#7c5ac7"),
                ("Macro F1", f"{macro_f1:.3f}", "Metrik utama antar kelas", "#d18a36"),
            ]
            eval_cols = st.columns(5)
            for col, item in zip(eval_cols, eval_metrics):
                with col:
                    st.markdown(render_stat(*item), unsafe_allow_html=True)

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                panel_open("Classification report")
                report = pd.DataFrame(
                    classification_report(
                        y_true, y_pred, labels=DISPLAY_ORDER,
                        output_dict=True, zero_division=0
                    )
                ).T
                st.dataframe(report.round(3), use_container_width=True)
                panel_close()
            with c2:
                panel_open("Confusion matrix", "Baris = label manual · Kolom = prediksi model.")
                cm = confusion_matrix(y_true, y_pred, labels=DISPLAY_ORDER)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(3), DISPLAY_ORDER)
                ax.set_yticks(range(3), DISPLAY_ORDER)
                ax.set_xlabel("Prediksi model", fontsize=9)
                ax.set_ylabel("Label manual", fontsize=9)
                for row in range(3):
                    for col in range(3):
                        ax.text(
                            col, row, f"{cm[row, col]:,}",
                            ha="center", va="center", fontweight="bold",
                            color="white" if cm[row, col] > cm.max() / 2 else "#26364d",
                        )
                fig.tight_layout()
                tutup_fig(fig)
                panel_close()
            st.markdown(
                '<div class="soft-note">Akurasi dapat terlihat tinggi ketika kelas tertentu mendominasi. '
                'Macro-F1 dan metrik per kelas membantu melihat performa model secara lebih seimbang.</div>',
                unsafe_allow_html=True,
            )
            panel_open("Contoh prediksi pada data uji")
            only_wrong = st.checkbox("Tampilkan hanya prediksi yang salah", value=True, key="only_wrong_eval")
            sample = evaluation[y_true != y_pred] if only_wrong else evaluation
            display_cols = [
                c for c in ["Komentar", "label_manual", "prediksi_model",
                            "prob_Pro", "prob_Kontra", "prob_Netral"]
                if c in sample.columns
            ]
            st.dataframe(sample[display_cols].head(500), use_container_width=True, height=350)
            panel_close()

    # Tab riwayat pelatihan
    with tabs[3]:
        history = muat("riwayat_pelatihan.csv")
        if history is None:
            st.info("File `riwayat_pelatihan.csv` belum tersedia.")
        else:
            required_history = {"epoch", "train_loss", "val_loss", "val_macro_f1"}
            if not required_history.issubset(history.columns):
                st.error("Kolom riwayat pelatihan belum lengkap: " + ", ".join(sorted(required_history - set(history.columns))))
            else:
                for col_name in ["epoch", "train_loss", "val_loss", "val_macro_f1"]:
                    history[col_name] = pd.to_numeric(history[col_name], errors="coerce")
                if "konfigurasi" not in history.columns:
                    history["konfigurasi"] = "Model"
                configs = history["konfigurasi"].dropna().unique().tolist()
                chart_cols = st.columns(min(max(len(configs), 1), 2))
                for index, (config, group) in enumerate(history.groupby("konfigurasi")):
                    with chart_cols[index % len(chart_cols)]:
                        panel_open(f"Konfigurasi {config}", "Loss training dan validation per epoch.")
                        fig, ax = plt.subplots(figsize=(5.5, 3.1))
                        ax.plot(group["epoch"], group["train_loss"], marker="o", label="Train loss", linewidth=2)
                        ax.plot(group["epoch"], group["val_loss"], marker="o", label="Validation loss", linewidth=2)
                        ax.set_xlabel("Epoch")
                        ax.set_ylabel("Loss")
                        ax.legend(frameon=False, fontsize=8)
                        ax.grid(alpha=.2, linestyle="--")
                        ax.spines[["top", "right"]].set_visible(False)
                        fig.tight_layout()
                        tutup_fig(fig)
                        panel_close()
                panel_open("Log riwayat pelatihan")
                st.dataframe(history, use_container_width=True)
                st.caption("Konfigurasi model dipilih berdasarkan macro-F1 pada data validasi, bukan data uji.")
                panel_close()

    # Tab SHAP agregat
    with tabs[4]:
        shap_data = muat("shap_kata_per_kelas.csv")
        if shap_data is None:
            st.info("File `shap_kata_per_kelas.csv` belum tersedia.")
        else:
            required_shap = {"bahasa", "kelas", "kata", "total", "muncul"}
            if not required_shap.issubset(shap_data.columns):
                st.error("Kolom SHAP belum lengkap: " + ", ".join(sorted(required_shap - set(shap_data.columns))))
            else:
                shap_data["total"] = pd.to_numeric(shap_data["total"], errors="coerce")
                shap_data["muncul"] = pd.to_numeric(shap_data["muncul"], errors="coerce")
                panel_open("Kontribusi kata berdasarkan SHAP", "Kata dengan kontribusi agregat terbesar pada kelas terpilih.")
                a, b = st.columns(2)
                languages = sorted(shap_data["bahasa"].dropna().unique().tolist())
                available_classes = [label for label in DISPLAY_ORDER if label in set(shap_data["kelas"])]
                language = a.selectbox("Bahasa", languages)
                chosen_class = b.selectbox("Kelas prediksi", available_classes)
                group = shap_data[
                    (shap_data["bahasa"] == language) & (shap_data["kelas"] == chosen_class)
                ].sort_values("total", ascending=False).head(15)
                if group.empty:
                    st.info("Tidak ada data SHAP untuk pilihan tersebut.")
                else:
                    fig, ax = plt.subplots(figsize=(7, max(2.7, .36 * len(group) + 1)))
                    ax.barh(group["kata"][::-1], group["total"][::-1], color=LABEL_COLORS[chosen_class])
                    ax.set_xlabel(f"Total kontribusi SHAP terhadap {chosen_class}")
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.tick_params(labelsize=9)
                    fig.tight_layout()
                    tutup_fig(fig)
                st.caption(
                    "Kata dengan nilai agregat tertinggi paling sering/kuat berkontribusi terhadap "
                    "prediksi kelas terpilih pada data penjelasan SHAP."
                )
                panel_close()

# ---------------------------------------------------------------------
# HALAMAN UJI KOMENTAR BARU
# ---------------------------------------------------------------------
else:
    page_header(
        "Inference / Prediction",
        "Uji Komentar Baru",
        "Analisis sikap komentar terhadap pemanfaatan Artificial Intelligence dalam pembelajaran.",
    )
    st.markdown(
        '<div class="soft-note">Model menghasilkan salah satu dari tiga kelas: <b>Pro</b>, '
        '<b>Kontra</b>, atau <b>Netral</b>. Prediksi merupakan keluaran model, bukan penilaian mutlak '
        'atas maksud penulis komentar.</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Pengaturan model", expanded=False):
        model_folder = st.text_input("Folder lokal atau repository Hugging Face", value=DEFAULT_MODEL, key="model_folder_input")

    try:
        tokenizer, model, class_order = muat_model(model_folder)
    except Exception as error:
        st.error(f"Model gagal dimuat: {error}")
        st.stop()

    one_tab, csv_tab = st.tabs(["Satu komentar", "Banyak komentar (CSV)"])

    with one_tab:
        left, right = st.columns([1.25, .75], gap="large")
        with left:
            panel_open("Input komentar", "Masukkan komentar YouTube berbahasa Indonesia atau Inggris.")
            examples = {
                "(Tulis komentar sendiri)": "",
                "Contoh Pro": "ChatGPT sangat membantu saya memahami materi kuliah, belajar jadi lebih mudah.",
                "Contoh Kontra": "AI will destroy students' critical thinking, schools should ban it.",
                "Contoh Netral": "Apakah AI sudah dipakai di sekolah negeri?",
            }
            def apply_example():
                selected_example = st.session_state.get("example_comment", "(Tulis komentar sendiri)")
                st.session_state.comment_input = examples[selected_example]

            example_choice = st.selectbox(
                "Gunakan contoh komentar",
                list(examples),
                key="example_comment",
                on_change=apply_example,
            )
            if "comment_input" not in st.session_state:
                st.session_state.comment_input = examples[example_choice]
            with st.form("form_analisis_komentar", clear_on_submit=False):
                comment = st.text_area(
                    "Komentar YouTube",
                    height=145,
                    placeholder="Tempel atau tulis komentar di sini...",
                    key="comment_input",
                )
                shap_enabled = st.checkbox("Aktifkan penjelasan SHAP (membutuhkan waktu lebih lama)", value=False)
                shap_evals = st.slider("Jumlah evaluasi SHAP", 100, 500, 200, 50, disabled=not shap_enabled)
                submitted = st.form_submit_button("Analisis komentar", type="primary", use_container_width=True)
            panel_close()

            if submitted:
                cleaned = bersihkan_teks(comment)
                if not any(char.isalpha() for char in cleaned):
                    st.warning("Komentar kosong atau tidak berisi huruf. Masukkan komentar terlebih dahulu.")
                else:
                    try:
                        with st.spinner("Model mBERT sedang menganalisis komentar..."):
                            probabilities = prediksi_probabilitas([cleaned], tokenizer, model)[0]
                            predicted_index = int(np.argmax(probabilities))
                            predicted_label = class_order[predicted_index]
                            result = {
                                "raw": comment,
                                "cleaned": cleaned,
                                "prob": probabilities.tolist(),
                                "label": predicted_label,
                                "shap_enabled": bool(shap_enabled),
                                "shap_evals": int(shap_evals),
                                "shap_values": None,
                                "shap_error": None,
                            }
                            if shap_enabled:
                                try:
                                    shap_values = hitung_shap(
                                        cleaned, tokenizer, model, int(shap_evals), class_order
                                    )
                                    result["shap_values"] = {
                                        "tokens": [str(x) for x in shap_values.data],
                                        "values": np.asarray(shap_values.values[:, predicted_index], dtype=float).tolist(),
                                    }
                                except Exception as shap_error:
                                    result["shap_error"] = str(shap_error)
                            st.session_state.hasil_analisis_satu = result
                    except Exception as error:
                        st.error(f"Analisis gagal dijalankan: {error}")

        with right:
            panel_open("Alur analisis")
            st.markdown(
                """
                **01 · Input**  
                Komentar dibersihkan dengan preprocessing yang digunakan aplikasi.

                **02 · Inferensi mBERT**  
                Teks dipasangkan dengan target penelitian dan diproses oleh model fine-tuning.

                **03 · Klasifikasi**  
                Probabilitas softmax dipetakan ke tiga kelas sesuai ID model.

                **04 · Interpretasi**  
                SHAP dapat digunakan untuk melihat kontribusi kata terhadap prediksi.
                """
            )
            panel_close()

        result = st.session_state.hasil_analisis_satu
        if result is not None:
            st.markdown("---")
            st.markdown("### Hasil analisis")
            label = result["label"]
            probability = np.asarray(result["prob"], dtype=float)
            confidence = float(probability[class_order.index(label)]) * 100
            st.markdown(
                f"""
                <div class="result-hero" style="--result-color:{LABEL_COLORS[label]}">
                  <div class="eyebrow">Prediksi stance</div>
                  <div class="result-label">{label}</div>
                  <div class="result-meta">{html.escape(PENJELASAN[label])}</div>
                  <div style="margin-top:12px;font-size:.82rem;color:#53647b">
                    Tingkat probabilitas kelas terpilih: <b style="color:#1b2a40">{confidence:.1f}%</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            r1, r2 = st.columns([1, 1])
            with r1:
                panel_open("Probabilitas setiap kelas", "Nilai softmax dari output model mBERT.")
                render_probabilities(probability, class_order)
                panel_close()
            with r2:
                panel_open("Komentar yang dianalisis")
                st.write(result["raw"])
                st.caption("Teks setelah preprocessing")
                st.code(result["cleaned"], language=None)
                panel_close()

            if result.get("shap_enabled"):
                st.markdown("### Interpretasi SHAP")
                if result.get("shap_error"):
                    st.warning(f"SHAP tidak berhasil dihitung: {result['shap_error']}")
                elif result.get("shap_values"):
                    tokens = result["shap_values"]["tokens"]
                    values = np.asarray(result["shap_values"]["values"], dtype=float)
                    panel_open(f"Kontribusi kata terhadap prediksi {label}")
                    st.markdown(
                        '<div class="small-muted">Hijau = mendorong prediksi ke kelas terpilih · '
                        'Merah = menjauhkan prediksi dari kelas terpilih. Arahkan kursor ke kata untuk melihat nilai.</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(sorot_html(tokens, values), unsafe_allow_html=True)
                    shap_table = pd.DataFrame({"Kata": tokens, "Kontribusi SHAP": values})
                    shap_table = shap_table[shap_table["Kata"].str.strip() != ""]
                    shap_table = shap_table.reindex(
                        shap_table["Kontribusi SHAP"].abs().sort_values(ascending=False).index
                    ).head(10)
                    if not shap_table.empty:
                        fig, ax = plt.subplots(figsize=(7, max(2.5, .38 * len(shap_table) + 1)))
                        bar_colors = [
                            "#16845b" if value > 0 else "#d0444b"
                            for value in shap_table["Kontribusi SHAP"][::-1]
                        ]
                        ax.barh(
                            shap_table["Kata"][::-1],
                            shap_table["Kontribusi SHAP"][::-1],
                            color=bar_colors,
                        )
                        ax.axvline(0, color="#718096", linewidth=.8)
                        ax.set_xlabel(f"Kontribusi terhadap probabilitas {label}")
                        ax.spines[["top", "right"]].set_visible(False)
                        fig.tight_layout()
                        tutup_fig(fig)
                    panel_close()
                    st.caption(
                        "SHAP menjelaskan kontribusi token pada prediksi kelas terpilih. "
                        "Penjelasan ini membantu interpretasi model dan bukan bukti sebab-akibat."
                    )
            st.download_button(
                "Unduh hasil analisis (JSON)",
                pd.Series(
                    {
                        "komentar": result["raw"],
                        "teks_bersih": result["cleaned"],
                        "prediksi_stance": result["label"],
                        **{f"prob_{class_order[i]}": float(probability[i]) for i in range(3)},
                    }
                ).to_json(force_ascii=False, indent=2).encode("utf-8"),
                "hasil_analisis_stance.json",
                "application/json",
                key="download_single_result",
            )

    with csv_tab:
        panel_open("Prediksi batch dari CSV", "Unggah CSV dan pilih kolom yang berisi komentar YouTube.")
        uploaded_csv = st.file_uploader("Pilih file CSV", type=["csv"], key="batch_csv_upload")
        if uploaded_csv is not None:
            try:
                uploaded_csv.seek(0)
                batch_df = pd.read_csv(uploaded_csv, dtype=str, sep=None, engine="python", encoding="utf-8-sig")
            except Exception:
                uploaded_csv.seek(0)
                try:
                    batch_df = pd.read_csv(uploaded_csv, dtype=str, sep=None, engine="python", encoding="latin-1")
                except Exception as error:
                    st.error(f"CSV gagal dibaca: {error}")
                    batch_df = pd.DataFrame()

            if batch_df.empty or len(batch_df.columns) == 0:
                st.warning("CSV kosong atau tidak memiliki kolom yang dapat dibaca.")
            else:
                selected_column = st.selectbox("Kolom komentar", batch_df.columns.tolist(), key="batch_text_column")
                st.caption(f"{len(batch_df):,} baris ditemukan. Pratinjau lima baris pertama.")
                st.dataframe(batch_df.head(5), use_container_width=True)
                limit = st.number_input(
                    "Maksimum baris yang diproses",
                    min_value=1,
                    max_value=max(1, len(batch_df)),
                    value=min(len(batch_df), 500),
                    step=1,
                )
                if st.button("Prediksi seluruh komentar", type="primary", key="run_batch_prediction"):
                    output = batch_df.head(int(limit)).copy()
                    output["teks_bersih"] = output[selected_column].apply(bersihkan_teks)
                    valid_mask = output["teks_bersih"].apply(lambda text: any(ch.isalpha() for ch in text))
                    output["prediksi_stance"] = ""
                    for label_name in class_order:
                        output[f"prob_{label_name}"] = np.nan

                    valid_indices = output.index[valid_mask].tolist()
                    progress = st.progress(0.0, text="Menyiapkan prediksi...")
                    if valid_indices:
                        for start in range(0, len(valid_indices), 64):
                            indices = valid_indices[start:start + 64]
                            probs = prediksi_probabilitas(
                                output.loc[indices, "teks_bersih"].tolist(),
                                tokenizer,
                                model,
                                ukuran_batch=16,
                            )
                            output.loc[indices, [f"prob_{name}" for name in class_order]] = probs
                            output.loc[indices, "prediksi_stance"] = [
                                class_order[int(idx)] for idx in probs.argmax(axis=1)
                            ]
                            progress.progress(
                                min((start + len(indices)) / len(valid_indices), 1.0),
                                text=f"Memproses {min(start + len(indices), len(valid_indices)):,}/{len(valid_indices):,} komentar",
                            )
                    output.loc[~valid_mask, "prediksi_stance"] = "(kosong)"
                    progress.empty()
                    st.session_state.hasil_prediksi_csv = output
                    st.success(
                        f"Selesai: {int(valid_mask.sum()):,} komentar diprediksi dan "
                        f"{int((~valid_mask).sum()):,} komentar kosong dilewati."
                    )

        batch_result = st.session_state.hasil_prediksi_csv
        if batch_result is not None:
            st.markdown("---")
            st.markdown("### Ringkasan prediksi batch")
            valid_results = batch_result[batch_result["prediksi_stance"].isin(DISPLAY_ORDER)]
            distribution = valid_results["prediksi_stance"].value_counts()
            metric_cols = st.columns(4)
            for col, label_name in zip(metric_cols[:3], DISPLAY_ORDER):
                count = int(distribution.get(label_name, 0))
                pct = count / max(len(valid_results), 1) * 100
                with col:
                    st.markdown(
                        render_stat(f"Prediksi {label_name}", f"{count:,}", f"{pct:.1f}% dari komentar valid", LABEL_COLORS[label_name]),
                        unsafe_allow_html=True,
                    )
            with metric_cols[3]:
                empty_count = int((batch_result["prediksi_stance"] == "(kosong)").sum())
                st.markdown(
                    render_stat("Komentar kosong", f"{empty_count:,}", "Tidak diprediksi", "#a0a9b5"),
                    unsafe_allow_html=True,
                )
            panel_open("Distribusi hasil prediksi")
            chart_series = distribution.reindex(DISPLAY_ORDER, fill_value=0)
            fig = grafik_batang(chart_series, "Jumlah prediksi per kelas")
            tutup_fig(fig)
            panel_close()
            panel_open("Tabel hasil prediksi")
            st.dataframe(batch_result, use_container_width=True, height=390)
            st.download_button(
                "Unduh hasil prediksi CSV",
                batch_result.to_csv(index=False).encode("utf-8-sig"),
                "hasil_prediksi_stance.csv",
                "text/csv",
                key="download_batch_result",
            )
            panel_close()

st.markdown(
    """
    <div style="padding:18px 0 4px;border-top:1px solid #e5eaf1;margin-top:24px;
                color:#8a96a6;font-size:.7rem;text-align:center">
      STANCE ANALYTICS · mBERT · PEMANFAATAN AI DALAM PEMBELAJARAN
    </div>
    """,
    unsafe_allow_html=True,
)
