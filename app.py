# =====================================================================
# Dashboard Deteksi Stance: Pemanfaatan AI dalam Pembelajaran
# Jalankan lokal: streamlit run app.py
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
from transformers import AutoTokenizer, BertForSequenceClassification
from huggingface_hub import snapshot_download

# ---------------------------- Pengaturan ----------------------------
TARGET = "Pemanfaatan Artificial Intelligence dalam Pembelajaran"
KELAS = ["Pro", "Kontra", "Netral"]
MAKS_PANJANG = 128

FOLDER_LOKAL = Path(__file__).parent / "model_mbert_stance"
REPO_HF = "kyyaa/stance-mbert-model"
ADA_BOBOT = (FOLDER_LOKAL / "model.safetensors").exists() or (FOLDER_LOKAL / "pytorch_model.bin").exists()
FOLDER_MODEL = str(FOLDER_LOKAL) if ADA_BOBOT else REPO_HF

FOLDER_DATA = Path(__file__).parent / "data_hasil"

WARNA = {"Pro": "#2e7d32", "Kontra": "#c62828", "Netral": "#546e7a"}
WARNA_KARTU = {
    "biru": "#2563eb", "ungu": "#7c3aed", "teal": "#0d9488",
    "hijau": "#16a34a", "pink": "#db2777", "oranye": "#ea580c",
    "cyan": "#0891b2", "indigo": "#4f46e5",
}
PENJELASAN = {
    "Pro": "Komentar cenderung **mendukung** pemanfaatan AI dalam pembelajaran.",
    "Kontra": "Komentar cenderung **menolak atau mengkhawatirkan** dampak AI dalam pembelajaran.",
    "Netral": "Komentar **tidak menunjukkan sikap yang jelas** terhadap target "
              "(bertanya, seimbang, atau tidak membahas AI dalam pembelajaran).",
}

st.set_page_config(
    page_title="Dashboard Stance AI dalam Pembelajaran",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- CSS ----------------------------
st.markdown("""
<style>
    header[data-testid="stHeader"] { display: none !important; }
    .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 2rem !important;
        max-width: 1450px;
    }
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    .stApp {
        background: linear-gradient(180deg, #f4f7fc 0%, #edf2f8 100%);
        color: #172033;
    }
    [data-testid="stMainBlockContainer"] {
        padding-left: clamp(1rem, 3vw, 2.5rem);
        padding-right: clamp(1rem, 3vw, 2.5rem);
    }
    button, input, textarea, [data-baseweb="select"] {
        border-radius: 10px !important;
    }
    div[data-testid="stRadio"] > label {
        font-weight: 700;
        color: #334155;
    }
    div[role="radiogroup"] {
        gap: 8px;
    }
    div[role="radiogroup"] label {
        background: #ffffff;
        border: 1px solid #dbe4f0;
        border-radius: 10px;
        padding: 8px 14px;
    }
    div[role="radiogroup"] label:has(input:checked) {
        background: #e8f0ff;
        border-color: #2563eb;
    }

    .dash-header {
        background: linear-gradient(90deg, #0b3b8c 0%, #1456b8 100%);
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(15, 55, 110, 0.13);
        color: #ffffff;
    }
    .dash-header h1 {
        font-size: 1.3rem !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        margin: 0 !important;
        padding: 0 !important;
        border: none !important;
    }
    .dash-header .sub { font-size: 0.8rem; color: #b6cdf5; margin-top: 4px; }

    section[data-testid="stSidebar"] {
        background: #0f172a !important;
        border-right: none !important;
        min-width: 240px !important;
        max-width: 300px !important;
    }
    section[data-testid="stSidebar"] * { color: #e2e8f0; }
    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 10px !important;
    }
    section[data-testid="stSidebar"] .stRadio > div { gap: 8px; }
    section[data-testid="stSidebar"] .stRadio label {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 4px;
        cursor: pointer;
        transition: all 0.15s;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        border-color: #60a5fa;
        background: #293548;
    }
    section[data-testid="stSidebar"] .stRadio label p {
        font-size: 0.85rem !important;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] details {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
    }
    section[data-testid="stSidebar"] .stTextInput input {
        background: #1e293b !important;
        color: #ffffff !important;
        border: 1px solid #334155 !important;
    }

    div[data-testid="column"] {
        padding-left: 8px !important;
        padding-right: 8px !important;
    }

    .stat-card {
        border-radius: 15px;
        padding: 17px 19px;
        box-shadow: 0 5px 16px rgba(15, 23, 42, 0.08);
        color: #ffffff;
        height: 100%;
        min-height: 96px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 4px;
    }
    .stat-card .label {
        font-size: 0.74rem;
        font-weight: 600;
        opacity: 0.88;
        letter-spacing: 0.3px;
    }
    .stat-card .value {
        font-size: 1.6rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 4px 0;
    }
    .stat-card .sub {
        font-size: 0.7rem;
        opacity: 0.8;
    }

    .panel {
        background: #ffffff;
        border-radius: 14px;
        padding: 18px 20px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
        margin-bottom: 16px;
    }
    .panel .panel-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 10px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: transparent;
        border-bottom: 2px solid #dfe5ee;
        margin-bottom: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 18px;
        font-size: 0.86rem;
        font-weight: 600;
        color: #64748b;
        background: transparent;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [data-baseweb="tab"]:hover { color: #1e293b; background: #f1f5f9; }
    .stTabs [aria-selected="true"] {
        color: #1456b8 !important;
        background: #ffffff !important;
        border-bottom: 2px solid #1456b8 !important;
    }

    .stButton > button[kind="primary"] {
        background: #1456b8;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 8px 22px;
    }
    .stButton > button[kind="primary"]:hover { background: #0b3b8c; }

    div[data-testid="stDataFrame"] {
        border: 1px solid #dfe5ee;
        border-radius: 8px;
        overflow: hidden;
    }

    .stCaption, div[data-testid="stCaptionContainer"] {
        color: #7c8798 !important;
        font-size: 0.78rem !important;
    }
    div[data-testid="stAlert"] { border-radius: 8px; font-size: 0.85rem; }

    /* --- Navigasi mobile --- */
    .nav-mobile-wrap { display: none; }

    @media (max-width: 768px) {
        .block-container, [data-testid="stMainBlockContainer"] {
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-top: 0.75rem !important;
        }
        section[data-testid="stSidebar"] {
            min-width: min(85vw, 300px) !important;
            max-width: min(85vw, 300px) !important;
        }
        div[role="radiogroup"] {
            flex-wrap: wrap !important;
        }
        div[role="radiogroup"] label {
            padding: 7px 10px !important;
            font-size: 0.78rem !important;
        }
        .stButton > button, .stDownloadButton > button {
            width: 100%;
            min-height: 42px;
        }
        div[data-testid="stDataFrame"] {
            overflow-x: auto !important;
        }
        .dash-header {
            padding: 12px 14px;
            border-radius: 10px;
        }
        .dash-header h1 { font-size: 1.05rem !important; }
        .dash-header .sub { font-size: 0.7rem; }

        .nav-mobile-wrap { display: block; margin-bottom: 8px; }

        .stat-card { min-height: 78px; padding: 12px 13px; }
        .stat-card .value { font-size: 1.3rem; }
        .panel { padding: 12px; }
        .stTabs [data-baseweb="tab"] {
            padding: 7px 10px;
            font-size: 0.76rem;
        }
    }

    /* Gaya radio mobile agar seperti tab garis bawah */
    .nav-mobile-wrap div[data-testid="stRadio"] > div {
        display: flex;
        gap: 4px;
        border-bottom: 2px solid #dfe5ee;
        margin-bottom: 4px;
    }
    .nav-mobile-wrap div[data-testid="stRadio"] label {
        padding: 8px 14px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748b;
        border-radius: 8px 8px 0 0;
        cursor: pointer;
    }
    .nav-mobile-wrap div[data-testid="stRadio"] label[data-checked="true"] {
        color: #1456b8 !important;
        border-bottom: 2px solid #1456b8 !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------- Helper ----------------------------
def kartu(label, value, sub, warna):
    return (
        f"<div class='stat-card' style='background:{warna}'>"
        f"<div class='label'>{label}</div>"
        f"<div class='value'>{value}</div>"
        f"<div class='sub'>{sub}</div>"
        f"</div>"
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


@st.cache_resource(show_spinner="Memuat model mBERT...")
def muat_model(folder: str):
    folder_path = Path(folder)
    bobot_tersedia = (
        (folder_path / "config.json").exists()
        and (
            (folder_path / "model.safetensors").exists()
            or (folder_path / "pytorch_model.bin").exists()
        )
    )
    if not bobot_tersedia:
        folder = snapshot_download(repo_id=folder, max_workers=1)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = BertForSequenceClassification.from_pretrained(folder)
    model.eval()
    nama = [model.config.id2label[i] for i in range(model.config.num_labels)]
    kelas_default = ["Pro", "Netral", "Kontra"]
    kelas = nama if set(nama) == set(KELAS) else kelas_default
    return tokenizer, model, kelas


def prediksi_probabilitas(daftar_teks, tokenizer, model, ukuran_batch=16):
    daftar_teks = [str(t) for t in daftar_teks]
    hasil = []
    with torch.no_grad():
        for i in range(0, len(daftar_teks), ukuran_batch):
            potong = daftar_teks[i:i + ukuran_batch]
            enc = tokenizer([TARGET] * len(potong), potong, truncation="only_second",
                            max_length=MAKS_PANJANG, padding=True, return_tensors="pt")
            hasil.append(torch.softmax(model(**enc).logits.float(), dim=-1).numpy())
    return np.vstack(hasil)


def hitung_shap(teks, tokenizer, model, max_evals, kelas_model):
    import shap
    masker = shap.maskers.Text(r"\W+")
    penjelas = shap.Explainer(
        lambda x: prediksi_probabilitas(x, tokenizer, model),
        masker,
        output_names=kelas_model,
    )
    return penjelas([teks], max_evals=max_evals, batch_size=16)[0]


def sorot_html(kata, nilai):
    skala = max(float(np.abs(nilai).max()), 1e-9)
    potongan = []
    for k, v in zip(kata, nilai):
        if not k.strip():
            potongan.append(html.escape(k))
            continue
        a = min(abs(v) / skala, 1.0) * 0.7
        warna = f"rgba(198,40,40,{a:.2f})" if v > 0 else f"rgba(21,101,192,{a:.2f})"
        potongan.append(
            f"<span style='background:{warna};padding:1px 3px;border-radius:2px'"
            f" title='{v:+.3f}'>{html.escape(k)}</span>"
        )
    return "<div style='line-height:2.1;font-size:1rem'>" + "".join(potongan) + "</div>"


@st.cache_data(show_spinner=False)
def baca_csv_lokal(path: str):
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, keep_default_na=False, na_values=[""])
        except UnicodeDecodeError:
            continue
    return None


def muat(nama):
    p = FOLDER_DATA / nama
    if p.exists():
        return baca_csv_lokal(str(p))
    up = st.session_state.get("unggah", {}).get(nama)
    if up is not None:
        return pd.read_csv(up, dtype=str, keep_default_na=False, na_values=[""])
    return None


def grafik_batang(seri, judul, ukuran=(5, 3)):
    fig, ax = plt.subplots(figsize=ukuran)
    seri = seri.reindex([k for k in KELAS if k in seri.index])
    nilai = seri.values
    warna = [WARNA[k] for k in seri.index]
    ax.bar(seri.index, nilai, color=warna, width=0.55)
    for i, v in enumerate(nilai):
        ax.text(i, v, f"{int(v):,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(judul, fontsize=10, fontweight="bold", color="#1e293b")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#555", labelsize=9)
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")
    if len(nilai) > 0 and max(nilai) > 0:
        ax.set_ylim(0, max(nilai) * 1.15)
    return fig


# ---------------------------- Header ----------------------------
st.markdown("""
<div class="dash-header">
    <h1>Dashboard Deteksi Stance — Pemanfaatan AI dalam Pembelajaran</h1>
    <div class="sub">Model mBERT fine-tuning · Kelas: Pro / Kontra / Netral</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------- Navigasi utama ----------------------------
# Hanya satu widget navigasi dipakai di semua perangkat.
# Ini mencegah state sidebar dan navigasi mobile saling menimpa saat Streamlit rerun.
halaman = st.radio(
    "Navigasi halaman",
    ["1. Hasil dari data saya", "2. Uji data baru"],
    horizontal=True,
    label_visibility="collapsed",
    key="halaman_aktif",
)

with st.sidebar:
    st.markdown("### Panduan")
    st.markdown(
        "- **Pro** — mendukung AI dalam pembelajaran\\n"
        "- **Kontra** — menolak atau mengkhawatirkan dampak AI\\n"
        "- **Netral** — tidak menunjukkan pandangan yang jelas"
    )
    st.caption("Dashboard deteksi stance, bukan analisis sentimen.")
    st.markdown("---")
    st.caption("Model: mBERT fine-tuning")

# =====================================================================
# HALAMAN 1: HASIL DARI DATA SAYA
# =====================================================================
if halaman.startswith("1"):
    with st.sidebar:
        with st.expander("Unggah file (jika belum ada di data_hasil)"):
            st.session_state.setdefault("unggah", {})
            for nama in ["dataset_label_final.csv", "dataset_split_mbert.csv",
                         "hasil_evaluasi_uji.csv", "riwayat_pelatihan.csv",
                         "shap_kata_per_kelas.csv"]:
                if not (FOLDER_DATA / nama).exists():
                    st.session_state["unggah"][nama] = st.file_uploader(
                        nama, type=["csv"], key="up_" + nama
                    )

    data = muat("dataset_label_final.csv")
    if data is None:
        st.warning(
            f"File `dataset_label_final.csv` belum ditemukan. Taruh di folder "
            f"`{FOLDER_DATA.name}/` di sebelah `app.py`, atau unggah lewat sidebar."
        )
        st.stop()
    for k in ("label_final", "sumber_label"):
        if k not in data.columns:
            st.error(f"Kolom `{k}` tidak ada di dataset_label_final.csv. Kolom yang ada: {list(data.columns)}")
            st.stop()

    n = len(data)
    n_manual = int((data["sumber_label"] == "Manual").sum())
    n_otomatis = n - n_manual
    pro = int((data["label_final"] == "Pro").sum())
    kontra = int((data["label_final"] == "Kontra").sum())
    netral = int((data["label_final"] == "Netral").sum())
    pk_manual = int(data.loc[data["sumber_label"] == "Manual", "label_final"].isin(["Pro", "Kontra"]).sum())

    baris = st.columns(6)
    kartu_data = [
        ("Total Komentar", f"{n:,}", "Relevant", WARNA_KARTU["ungu"]),
        ("Label Manual", f"{n_manual:,}", f"{n_manual / max(n, 1) * 100:.1f}% dari total", WARNA_KARTU["biru"]),
        ("Label Otomatis", f"{n_otomatis:,}", f"{n_otomatis / max(n, 1) * 100:.1f}% dari total", WARNA_KARTU["teal"]),
        ("Kelas Pro", f"{pro:,}", f"{pro / max(n, 1) * 100:.1f}% · Pro+Kontra manual: {pk_manual:,}", WARNA_KARTU["hijau"]),
        ("Kelas Kontra", f"{kontra:,}", f"{kontra / max(n, 1) * 100:.1f}% · Rasio P:K {pro / max(kontra, 1):.2f}", WARNA_KARTU["pink"]),
        ("Kelas Netral", f"{netral:,}", f"{netral / max(n, 1) * 100:.1f}% dari semua", WARNA_KARTU["cyan"]),
    ]
    for col, (lb, vl, sb, wr) in zip(baris, kartu_data):
        with col:
            st.markdown(kartu(lb, vl, sb, wr), unsafe_allow_html=True)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    t_dist, t_komentar, t_split, t_model, t_uji, t_shap = st.tabs(
        ["Distribusi label", "Telusuri komentar", "Pembagian data",
         "Pelatihan", "Evaluasi data uji", "SHAP"]
    )

    with t_dist:
        a, b = st.columns(2)
        with a:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.pyplot(grafik_batang(data["label_final"].value_counts(), "Label final (semua Relevant)"))
            st.markdown("</div>", unsafe_allow_html=True)
        with b:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.pyplot(grafik_batang(
                data.loc[data["sumber_label"] == "Manual", "label_final"].value_counts(),
                "Label manual saja"
            ))
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        tab = pd.crosstab(data["sumber_label"], data["label_final"]).reindex(columns=KELAS, fill_value=0)
        tab["Total"] = tab.sum(axis=1)
        tab.loc["Total"] = tab.sum()
        st.dataframe(tab, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if {"label_otomatis", "label_manual"} <= set(data.columns):
            st.markdown("<div class='panel'><div class='panel-title'>Label otomatis vs label manual</div>",
                        unsafe_allow_html=True)
            sm = data[data["label_manual"].notna()]
            ct = pd.crosstab(sm["label_otomatis"], sm["label_manual"]).reindex(
                index=KELAS, columns=KELAS, fill_value=0
            )
            ct.index = [f"Otomatis: {k}" for k in KELAS]
            ct.columns = [f"Manual: {k}" for k in KELAS]
            st.dataframe(ct, width="stretch")
            cocok = (sm["label_otomatis"] == sm["label_manual"]).mean() * 100
            st.caption(
                f"Kesesuaian label otomatis dengan label manual: {cocok:.1f}% dari {len(sm):,} komentar. "
                "Label otomatis adalah label lemah (weak label), jadi tidak dipakai sebagai acuan evaluasi."
            )
            st.markdown("</div>", unsafe_allow_html=True)

    with t_komentar:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1, 1, 2])
        pilih_label = f1.multiselect("Label final", KELAS, default=KELAS)
        pilih_sumber = f2.multiselect("Sumber label", ["Manual", "Otomatis"], default=["Manual", "Otomatis"])
        cari = f3.text_input("Cari kata dalam komentar")
        kol_teks = "Komentar" if "Komentar" in data.columns else "teks_bersih"
        tampil = data[data["label_final"].isin(pilih_label) & data["sumber_label"].isin(pilih_sumber)]
        if cari:
            tampil = tampil[tampil[kol_teks].fillna("").str.contains(cari, case=False, regex=False)]
        st.write(f"**{len(tampil):,}** komentar cocok")
        kolom_pilihan = [k for k in ["id_unik", kol_teks, "label_otomatis", "label_manual",
                                     "label_final", "sumber_label"] if k in tampil.columns]
        st.dataframe(tampil[kolom_pilihan].head(1000), width="stretch", height=420)
        st.download_button(
            "Unduh hasil filter (CSV)",
            tampil[kolom_pilihan].to_csv(index=False).encode("utf-8-sig"),
            "komentar_terfilter.csv", "text/csv"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with t_split:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        sp = muat("dataset_split_mbert.csv")
        if sp is None or "bagian" not in sp.columns:
            st.info("Butuh `dataset_split_mbert.csv`.")
        else:
            nama_bagian = {
                "latih_manual": "Latih (manual)",
                "validasi_manual": "Validasi (manual)",
                "latih_otomatis": "Latih tambahan (otomatis)",
                "uji_independen": "Uji independen (manual)",
            }
            tabel = pd.crosstab(sp["bagian"], sp["label_final"]).reindex(columns=KELAS, fill_value=0)
            tabel["Total"] = tabel.sum(axis=1)
            tabel.index = [nama_bagian.get(i, i) for i in tabel.index]
            st.dataframe(tabel, width="stretch")
            st.caption(
                "Data uji independen hanya berasal dari label manual dan tidak dipakai untuk pelatihan "
                "maupun pemilihan model."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with t_model:
        rw = muat("riwayat_pelatihan.csv")
        if rw is None:
            st.info("Butuh `riwayat_pelatihan.csv`.")
        else:
            for k in ("epoch", "train_loss", "val_loss", "val_macro_f1"):
                rw[k] = pd.to_numeric(rw[k], errors="coerce")
            cols = st.columns(rw["konfigurasi"].nunique())
            for col, (nama, g) in zip(cols, rw.groupby("konfigurasi")):
                with col:
                    st.markdown("<div class='panel'>", unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(4.5, 3))
                    ax.plot(g["epoch"], g["train_loss"], marker="o", label="Loss latih", linewidth=2)
                    ax.plot(g["epoch"], g["val_loss"], marker="o", label="Loss validasi", linewidth=2)
                    ax.set_title(f"Konfigurasi {nama}", fontsize=10, fontweight="bold", color="#1e293b")
                    ax.set_xlabel("Epoch", fontsize=9)
                    ax.legend(frameon=False, fontsize=8)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.grid(alpha=0.25, linestyle="--")
                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.dataframe(rw, width="stretch")
            st.caption("Konfigurasi dipilih berdasarkan macro-F1 pada data validasi, bukan data uji.")
            st.markdown("</div>", unsafe_allow_html=True)

    with t_uji:
        ev = muat("hasil_evaluasi_uji.csv")
        if ev is None:
            st.info("Butuh `hasil_evaluasi_uji.csv`.")
        else:
            from sklearn.metrics import (accuracy_score, classification_report,
                                         confusion_matrix, precision_recall_fscore_support)
            y, p = ev["label_manual"], ev["prediksi_model"]
            acc = accuracy_score(y, p)
            pr, rc, f1, _ = precision_recall_fscore_support(
                y, p, labels=KELAS, average="macro", zero_division=0
            )

            baris = st.columns(5)
            for col, (lb, vl, sb, wr) in zip(baris, [
                ("Jumlah data uji", f"{len(ev):,}", "sampel uji independen", WARNA_KARTU["ungu"]),
                ("Akurasi", f"{acc * 100:.2f}%", "overall accuracy", WARNA_KARTU["biru"]),
                ("Macro precision", f"{pr:.3f}", "rata-rata kelas", WARNA_KARTU["teal"]),
                ("Macro recall", f"{rc:.3f}", "rata-rata kelas", WARNA_KARTU["hijau"]),
                ("Macro F1", f"{f1:.3f}", "metrik utama", WARNA_KARTU["oranye"]),
            ]):
                with col:
                    st.markdown(kartu(lb, vl, sb, wr), unsafe_allow_html=True)

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            a, b = st.columns(2)
            with a:
                st.markdown("<div class='panel'><div class='panel-title'>Classification report</div>",
                            unsafe_allow_html=True)
                lap = pd.DataFrame(
                    classification_report(y, p, labels=KELAS, output_dict=True, zero_division=0)
                ).T
                st.dataframe(lap.round(3), width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)
            with b:
                st.markdown("<div class='panel'><div class='panel-title'>Confusion matrix</div>",
                            unsafe_allow_html=True)
                cm = confusion_matrix(y, p, labels=KELAS)
                fig, ax = plt.subplots(figsize=(4.5, 3.8))
                ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(3), KELAS)
                ax.set_yticks(range(3), KELAS)
                ax.set_xlabel("Prediksi model")
                ax.set_ylabel("Label manual (asli)")
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontweight="bold",
                                color="white" if cm[i, j] > cm.max() / 2 else "black")
                st.pyplot(fig)
                plt.close(fig)
                st.markdown("</div>", unsafe_allow_html=True)

            st.caption(
                "Akurasi bisa tampak tinggi karena kelas Netral mendominasi. "
                "Macro-F1 dan metrik per kelas lebih jujur menilai kemampuan mendeteksi Pro dan Kontra."
            )
            st.markdown("<div class='panel'><div class='panel-title'>Contoh prediksi</div>",
                        unsafe_allow_html=True)
            salah = st.checkbox("Tampilkan hanya yang salah prediksi", value=True)
            cuplikan = ev[ev["label_manual"] != ev["prediksi_model"]] if salah else ev
            kol = [k for k in ["Komentar", "label_manual", "prediksi_model",
                               "prob_Pro", "prob_Kontra", "prob_Netral"] if k in cuplikan.columns]
            st.dataframe(cuplikan[kol].head(500), width="stretch", height=360)
            st.markdown("</div>", unsafe_allow_html=True)

    with t_shap:
        sh = muat("shap_kata_per_kelas.csv")
        if sh is None:
            st.info("Butuh `shap_kata_per_kelas.csv`.")
        else:
            sh["total"] = pd.to_numeric(sh["total"], errors="coerce")
            sh["muncul"] = pd.to_numeric(sh["muncul"], errors="coerce")
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            a, b = st.columns(2)
            bhs = a.selectbox("Bahasa", sorted(sh["bahasa"].unique()))
            kls = b.selectbox("Kelas prediksi", [k for k in KELAS if k in set(sh["kelas"])])
            g = sh[(sh["bahasa"] == bhs) & (sh["kelas"] == kls)].sort_values(
                "total", ascending=False
            ).head(15)
            fig, ax = plt.subplots(figsize=(6, 0.35 * len(g) + 1))
            ax.barh(g["kata"][::-1], g["total"][::-1], color=WARNA[kls])
            ax.set_xlabel(f"Total kontribusi SHAP terhadap «{kls}»", fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=9)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "Kata di atas paling kuat mendorong model memprediksi kelas terpilih. "
                "Jika kata-kata ini mirip kamus pelabelan, model sebagian besar mengandalkan kata kunci."
            )
            st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# HALAMAN 2: UJI DATA BARU
# =====================================================================
else:
    st.subheader("Uji komentar baru")
    st.caption("Masukkan komentar berbahasa Indonesia atau Inggris untuk memprediksi pandangannya terhadap pemanfaatan AI dalam pembelajaran.")
    folder = st.sidebar.text_input("Folder / repo model", value=FOLDER_MODEL)
    st.info(  
            "Model dilatih dengan label otomatis (weak label) dan label manual. "
            "Hasil adalah dugaan model, bukan kebenaran mutlak."
    )
    try:
        tokenizer, model, KLS = muat_model(folder)
    except Exception as e:
        st.error(f"Model gagal dimuat: {e}")
        st.stop()

    tab1, tab2 = st.tabs(["Satu komentar", "Banyak komentar (CSV)"])

    with tab1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        contoh = {
            "(tulis sendiri)": "",
            "Contoh Pro": "ChatGPT sangat membantu saya memahami materi kuliah, belajar jadi lebih mudah.",
            "Contoh Kontra": "AI will destroy students' critical thinking, schools should ban it.",
            "Contoh Netral": "Apakah AI sudah dipakai di sekolah negeri?",
        }
        pilih = st.selectbox("Contoh cepat", list(contoh))
        komentar = st.text_area(
            "Komentar", value=contoh[pilih], height=120,
            placeholder="Tulis komentar dalam Bahasa Indonesia atau Inggris..."
        )
        pakai_shap = st.checkbox("Tampilkan penjelasan SHAP (proses lebih lama)", value=False)
        max_evals = st.slider("Ketelitian SHAP", 100, 500, 200, 50) if pakai_shap else 200
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Analisis", type="primary"):
            bersih = bersihkan_teks(komentar)
            if not any(c.isalpha() for c in bersih):
                st.warning("Komentar kosong atau tidak berisi huruf.")
            else:
                prob = prediksi_probabilitas([bersih], tokenizer, model)[0]
                idx = int(prob.argmax())
                label = KLS[idx]
                keyakinan = prob[idx] * 100

                baris = st.columns(3)
                with baris[0]:
                    st.markdown(
                        kartu("Prediksi", label, PENJELASAN[label].replace("**", ""), WARNA[label]),
                        unsafe_allow_html=True
                    )
                with baris[1]:
                    st.markdown(
                        kartu("Keyakinan model", f"{keyakinan:.1f}%",
                              "probabilitas kelas terpilih", WARNA_KARTU["biru"]),
                        unsafe_allow_html=True
                    )
                with baris[2]:
                    st.markdown(
                        kartu("Probabilitas tertinggi", f"{keyakinan:.1f}%",
                              "softmax output", WARNA_KARTU["teal"]),
                        unsafe_allow_html=True
                    )

                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

                c1, c2 = st.columns([1, 2])
                with c1:
                    st.markdown("<div class='panel'><div class='panel-title'>Probabilitas per kelas</div>",
                                unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(5, 2.2))
                    ax.barh(KLS, prob * 100, color=[WARNA[k] for k in KLS])
                    ax.set_xlim(0, 100)
                    ax.set_xlabel("Probabilitas (%)", fontsize=9)
                    ax.invert_yaxis()
                    for i, v in enumerate(prob * 100):
                        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.tick_params(labelsize=9)
                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown("</div>", unsafe_allow_html=True)

                with c2:
                    st.markdown("<div class='panel'><div class='panel-title'>Penjelasan kelas</div>",
                                unsafe_allow_html=True)
                    st.markdown(PENJELASAN[label])
                    st.caption("Kelas dipilih berdasarkan probabilitas tertinggi dari softmax output model.")
                    st.markdown("</div>", unsafe_allow_html=True)

                if pakai_shap:
                    with st.spinner("Menghitung SHAP..."):
                        sv = hitung_shap(bersih, tokenizer, model, max_evals, KLS)
                        kata = list(sv.data)
                        nilai = sv.values[:, idx]

                    st.markdown(
                        f"<div class='panel'><div class='panel-title'>"
                        f"Kata yang mempengaruhi prediksi «{label}»</div>",
                        unsafe_allow_html=True
                    )
                    st.markdown(
                        "🟥 **merah** = mendorong ke kelas ini · 🟦 **biru** = menjauhkan dari kelas ini. "
                        "Arahkan kursor ke kata untuk melihat nilainya."
                    )
                    st.markdown(sorot_html(kata, nilai), unsafe_allow_html=True)

                    tabel = pd.DataFrame({"Kata": kata, "Kontribusi SHAP": nilai})
                    tabel = tabel[tabel["Kata"].str.strip() != ""]
                    tabel = tabel.reindex(
                        tabel["Kontribusi SHAP"].abs().sort_values(ascending=False).index
                    ).head(10)

                    fig2, ax2 = plt.subplots(figsize=(6, 0.4 * len(tabel) + 1))
                    ax2.barh(
                        tabel["Kata"][::-1],
                        tabel["Kontribusi SHAP"][::-1],
                        color=["#c62828" if v > 0 else "#1565c0"
                               for v in tabel["Kontribusi SHAP"][::-1]]
                    )
                    ax2.axvline(0, color="#444", lw=0.8)
                    ax2.set_xlabel(f"Kontribusi terhadap probabilitas «{label}»", fontsize=9)
                    ax2.spines["top"].set_visible(False)
                    ax2.spines["right"].set_visible(False)
                    ax2.tick_params(labelsize=9)
                    st.pyplot(fig2)
                    plt.close(fig2)

                    st.caption(
                        "SHAP di sini bekerja per kata (komentar dipecah menurut kata, target tetap "
                        "dipasangkan). Nilai bersifat aditif: jumlah kontribusi = selisih probabilitas "
                        "dari nilai dasar."
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

    with tab2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.write("Unggah file CSV berisi komentar. Hasil prediksi bisa diunduh.")
        berkas = st.file_uploader("File CSV", type=["csv"])
        if berkas is not None:
            try:
                df = pd.read_csv(berkas, dtype=str, sep=None, engine="python", encoding="utf-8-sig")
            except Exception:
                berkas.seek(0)
                df = pd.read_csv(berkas, dtype=str, sep=None, engine="python", encoding="latin-1")

            if df.empty or len(df.columns) == 0:
                st.error("CSV tidak berisi data atau kolom yang dapat dibaca.")
                st.stop()

            kolom = st.selectbox("Kolom yang berisi komentar", list(df.columns))
            st.dataframe(df.head(5), width="stretch")
            batas = st.number_input(
                "Maksimum baris diproses",
                min_value=1,
                max_value=max(1, len(df)),
                value=min(len(df), 500),
                step=1,
            )

            if st.button("Prediksi semua", type="primary"):
                sub = df.head(int(batas)).copy()
                sub["teks_bersih"] = sub[kolom].apply(bersihkan_teks)
                ada = sub["teks_bersih"].apply(lambda t: any(c.isalpha() for c in t))
                sub["prediksi_stance"] = ""
                for k in KLS:
                    sub[f"prob_{k}"] = np.nan

                progres = st.progress(0.0)
                idx_ada = sub.index[ada]
                for i in range(0, len(idx_ada), 64):
                    bagian = idx_ada[i:i + 64]
                    p = prediksi_probabilitas(
                        sub.loc[bagian, "teks_bersih"].tolist(), tokenizer, model
                    )
                    sub.loc[bagian, [f"prob_{k}" for k in KLS]] = p
                    sub.loc[bagian, "prediksi_stance"] = [KLS[j] for j in p.argmax(1)]
                    progres.progress(min((i + 64) / max(len(idx_ada), 1), 1.0))
                progres.empty()

                sub.loc[~ada, "prediksi_stance"] = "(kosong)"
                st.success(
                    f"Selesai: {int(ada.sum())} komentar diprediksi, "
                    f"{int((~ada).sum())} dilewati (kosong)."
                )

                dist = sub["prediksi_stance"].value_counts()
                baris = st.columns(4)
                total_valid = int(ada.sum())
                for i, k in enumerate(["Pro", "Kontra", "Netral"]):
                    jml = int(dist.get(k, 0))
                    persen = (jml / total_valid * 100) if total_valid else 0
                    with baris[i]:
                        st.markdown(
                            kartu(f"Prediksi {k}", f"{jml:,}", f"{persen:.1f}%", WARNA[k]),
                            unsafe_allow_html=True
                        )
                with baris[3]:
                    st.markdown(
                        kartu("Kosong", f"{int((~ada).sum()):,}", "dilewati", WARNA_KARTU["oranye"]),
                        unsafe_allow_html=True
                    )

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                st.bar_chart(dist)
                st.dataframe(sub, width="stretch")
                st.download_button(
                    "Unduh hasil (CSV)",
                    sub.to_csv(index=False).encode("utf-8-sig"),
                    "hasil_prediksi_stance.csv", "text/csv"
                )
        st.markdown("</div>", unsafe_allow_html=True)