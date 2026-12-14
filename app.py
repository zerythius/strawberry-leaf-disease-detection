import io
import json
import threading
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "stroberi" / "output" / "run_5kelas_v2" / "model_stroberi.tflite"
LABELS_PATH = ROOT_DIR / "stroberi" / "output" / "run_5kelas_v2" / "labels.json"
CONFIDENCE_THRESHOLD = 0.6
INFERENCE_LOCK = threading.Lock()

INFO_PENYAKIT = {
    "healthy": {
        "nama": "Daun sehat",
        "saran": "Pertahankan penyiraman dan pemupukan rutin. Pantau daun secara berkala.",
    },
    "angular_leafspot": {
        "nama": "Bercak daun bersudut",
        "saran": "Kurangi penyiraman dari atas daun dan pangkas bagian yang terinfeksi.",
    },
    "leaf_scorch": {
        "nama": "Daun gosong",
        "saran": "Bersihkan sisa daun kering dan jaga sirkulasi udara di sekitar tanaman.",
    },
    "leaf_spot": {
        "nama": "Bercak daun",
        "saran": "Buang daun yang berbercak dan hindari kelembapan berlebih.",
    },
    "powdery_mildew_leaf": {
        "nama": "Embun tepung",
        "saran": "Kurangi naungan berlebih dan pangkas bagian yang tertutup lapisan putih.",
    },
}

st.set_page_config(
    page_title="Deteksi Daun Stroberi",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --text-color: #1a2421;
        --secondary-text-color: #374151;
    }
    [data-testid="stAppViewContainer"] {
        background: #f3f4f1;
        color: #1a2421;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: #ffffff;
        color: #1a2421;
        border-right: 1px solid #e5e7eb;
        box-shadow: 0 12px 32px rgba(15, 23, 42, .16);
    }
    [data-testid="stDeployButton"],
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-testid="stToolbar"] {
        visibility: hidden !important;
        pointer-events: none !important;
    }
    [data-testid="stMainMenu"],
    #MainMenu {
        display: none !important;
    }
    [data-testid="stSidebar"][data-collapsed="false"] {
        position: fixed !important;
        top: 0 !important;
        bottom: 0 !important;
        left: 0 !important;
        z-index: 1000000 !important;
        width: min(300px, 85vw) !important;
        max-width: 85vw !important;
        height: 100vh !important;
        flex: none !important;
        box-shadow: 0 12px 32px rgba(15, 23, 42, .24);
    }
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        padding: 0 !important;
        background: #ffffff !important;
        border: 1px solid #d1d5db !important;
        border-radius: 9px !important;
        color: #1f2937 !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, .16);
    }
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        position: fixed !important;
        top: 12px !important;
        left: 12px !important;
        z-index: 1000001 !important;
        visibility: visible !important;
        pointer-events: auto !important;
    }
    [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
    [data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"],
    [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stExpandSidebarButton"] svg {
        color: #1f2937 !important;
        fill: #1f2937 !important;
    }
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarCollapsedControl"]:hover,
    [data-testid="stExpandSidebarButton"]:hover {
        background: #f3f4f6 !important;
    }
    [data-testid="stSidebarCollapseButton"] button {
        background: #f3f4f6 !important;
        border: 1px solid #d1d5db !important;
        color: #1f2937 !important;
        opacity: 1 !important;
        visibility: visible !important;
    }
    [data-testid="stSidebarCollapseButton"] {
        opacity: 1 !important;
        visibility: visible !important;
    }
    [data-testid="stSidebar"][data-collapsed="false"] [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebar"][data-collapsed="false"] [data-testid="stSidebarCollapseButton"] button {
        opacity: 1 !important;
        pointer-events: auto !important;
        visibility: visible !important;
    }
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        color: #1a2421 !important;
    }
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
        color: #374151 !important;
    }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 2.2rem 2.4rem; border-radius: 24px; color: #fff;
        background: linear-gradient(120deg, #173f35 0%, #28785c 100%);
        margin-bottom: 1.3rem;
    }
    .hero-kicker {
        display: inline-block; padding: .35rem .7rem; border-radius: 999px;
        background: rgba(255,255,255,.15); font-size: .82rem; margin-bottom: .8rem;
        color: #f0fdf4 !important;
    }
    .hero h1 {
        color: #ffffff !important; font-size: clamp(2rem, 4vw, 3rem);
        margin: 0 0 .45rem;
    }
    .hero p {
        color: #e5f3e9 !important; font-size: 1.05rem;
        margin: 0; max-width: 700px;
    }
    .stat-card {
        background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;
        padding: 1rem 1.15rem; min-height: 88px;
    }
    .stat-label { color: #4b5563; font-size: .82rem; margin-bottom: .25rem; }
    .stat-value { color: #1a2421; font-size: 1.08rem; font-weight: 700; }
    .panel-title { color: #173f35; font-weight: 700; }
    div[data-testid="stMetric"] {
        background: #ffffff !important; border: 1px solid #e5e7eb;
        padding: 1rem; border-radius: 16px;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #1a2421 !important;
    }
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] p,
    [data-testid="stRadio"] span,
    [data-testid="stFileUploaderDropzone"] * {
        color: #1a2421 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 1px dashed #9ca3af !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: #f3f4f6 !important;
        border: 1px solid #d1d5db !important;
    }
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileChip"] {
        background: #f3f4f6 !important;
        border: 1px solid #d1d5db !important;
        color: #1f2937 !important;
    }
    [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileChip"] * {
        background-color: transparent !important;
        color: #1f2937 !important;
    }
    [data-testid="stFileUploaderFile"] button,
    [data-testid="stFileChip"] button {
        background: #e5e7eb !important;
        border: 1px solid #d1d5db !important;
    }
    [data-testid="stCameraInput"] > div {
        background: #f8fafc !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stCameraInputWebcamStyledBox"] {
        background: #f8fafc !important;
    }
    [data-testid="stCameraInput"] button {
        background: #1b4332 !important;
        border: 1px solid #1b4332 !important;
        border-radius: 0 0 12px 12px !important;
        width: 100% !important;
        color: #ffffff !important;
        opacity: 1 !important;
    }
    [data-testid="stCameraInput"] button:hover:not(:disabled) {
        background: #143326 !important;
        border-color: #143326 !important;
        color: #ffffff !important;
    }
    [data-testid="stAlert"] {
        background: transparent !important;
        border: 0 !important;
    }
    [data-testid="stAlertContainer"] {
        background: transparent !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stAlertContentSuccess"] {
        background: #e8f5e9 !important;
        color: #1b4332 !important;
    }
    [data-testid="stAlertContentInfo"] {
        background: #eff6ff !important;
        color: #1e3a8a !important;
    }
    [data-testid="stAlertContentWarning"] {
        background: #fef3c7 !important;
        color: #78350f !important;
    }
    [data-testid="stAlertContentError"] {
        background: #fef2f2 !important;
        color: #991b1b !important;
    }
    [data-testid^="stAlertContent"] * {
        background-color: transparent !important;
    }
    [data-testid="stAlertContentSuccess"] *,
    [data-testid="stAlertContentSuccess"] p {
        color: #1b4332 !important;
    }
    [data-testid="stAlertContentInfo"] *,
    [data-testid="stAlertContentInfo"] p {
        color: #1e3a8a !important;
    }
    [data-testid="stAlertContentWarning"] *,
    [data-testid="stAlertContentWarning"] p {
        color: #78350f !important;
    }
    [data-testid="stAlertContentError"] *,
    [data-testid="stAlertContentError"] p {
        color: #991b1b !important;
    }
    [data-testid="stExpander"] {
        background: #ffffff !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 14px;
    }
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #ffffff !important;
    }
    [data-testid="stExpander"] summary {
        background: #f8fafc !important;
        border: 0 !important;
        border-bottom: 1px solid #e5e7eb !important;
        color: #1f2937 !important;
    }
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] {
        background-color: transparent !important;
        color: #1f2937 !important;
        fill: #1f2937 !important;
    }
    @media (max-width: 768px) {
        .block-container {
            max-width: 100%;
            padding: 1rem !important;
            padding-bottom: 2rem !important;
        }
        .hero {
            padding: 1.35rem 1.15rem;
            border-radius: 18px;
            margin-bottom: 1rem;
        }
        .hero-kicker {
            font-size: .74rem;
            margin-bottom: .65rem;
        }
        .hero h1 {
            font-size: 1.75rem;
            line-height: 1.2;
        }
        .hero p {
            font-size: .95rem;
            line-height: 1.45;
        }
        .stat-card {
            min-height: 0;
            height: 100%;
            padding: .85rem .9rem;
        }
        .st-key-metrics-grid .stat-card {
            height: auto;
            min-height: 88px;
        }
        .stat-label { font-size: .76rem; }
        .stat-value {
            font-size: .96rem;
            line-height: 1.3;
            overflow-wrap: anywhere;
        }
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 1.25rem !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 0 0 auto !important;
            width: 100% !important;
            min-width: 0 !important;
            padding: 0 !important;
        }
        .st-key-metrics-grid [data-testid="stHorizontalBlock"] {
            display: grid !important;
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            column-gap: .75rem !important;
            row-gap: 1.25rem !important;
        }
        .st-key-metrics-grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
        .st-key-metrics-grid [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: none !important;
            min-width: 0 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            box-sizing: border-box;
            width: 100%;
            padding: .85rem !important;
        }
        [data-testid="stImage"],
        [data-testid="stImage"] img {
            max-width: 100% !important;
        }
        [data-testid="stImage"] img {
            height: auto !important;
            object-fit: contain;
        }
        div[data-testid="stMetric"] { padding: .85rem; }
        [data-testid="stProgressBar"] { max-width: 100%; }
        [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"])
        [data-testid="stMainBlockContainer"] {
            padding-top: 3.5rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">🍓 Asisten pemeriksaan tanaman</div>
        <h1>Kenali kondisi daun stroberi</h1>
        <p>Unggah foto atau ambil gambar daun untuk melihat prediksi kondisi dan saran penanganan awal.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(key="metrics-grid"):
    stat_columns = st.columns(4)
    for column, label, value in zip(
        stat_columns,
        ("Kategori", "Ukuran input", "Pemrosesan", "Model"),
        ("5 kondisi daun", "224 × 224 piksel", "Di perangkat lokal", "TensorFlow Lite"),
    ):
        with column:
            st.markdown(
                f'<div class="stat-card"><div class="stat-label">{label}</div>'
                f'<div class="stat-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

with st.sidebar:
    st.markdown("## 🍃 Panduan")
    st.write("1. Pilih **Unggah foto** atau **Kamera**.")
    st.write("2. Gunakan foto daun yang fokus dan cukup terang.")
    st.write("3. Lihat prediksi dan tingkat keyakinannya.")
    st.divider()
    st.caption(
        "Aplikasi ini mengklasifikasikan daun ke dalam lima kategori. "
        "Hasilnya merupakan pemeriksaan awal, bukan pengganti diagnosis ahli."
    )


@st.cache_resource
def load_model_and_labels(model_path: str, labels_path: str):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    with open(labels_path, encoding="utf-8") as labels_file:
        labels_data = json.load(labels_file)

    if isinstance(labels_data, list) and all(isinstance(item, str) for item in labels_data):
        labels = labels_data
    elif isinstance(labels_data, dict):
        try:
            labels = [labels_data[str(index)] for index in range(len(labels_data))]
        except KeyError as error:
            raise ValueError("Urutan kelas pada labels.json tidak lengkap.") from error
    else:
        raise ValueError("Format labels.json harus berupa daftar atau objek kelas.")

    input_shape = input_detail["shape"]
    output_shape = output_detail["shape"]
    if len(input_shape) != 4 or input_shape[-1] != 3:
        raise ValueError(f"Bentuk input model tidak didukung: {input_shape}")
    if np.dtype(input_detail["dtype"]) != np.dtype(np.float32):
        raise ValueError(f"Tipe input model tidak didukung: {input_detail['dtype']}")
    if len(output_shape) != 2 or output_shape[-1] != len(labels):
        raise ValueError("Jumlah kelas di labels.json tidak sesuai dengan output model.")

    return interpreter, input_detail, output_detail, labels


if not MODEL_PATH.is_file():
    st.error(f"File model tidak ditemukan: {MODEL_PATH}")
    st.stop()
if not LABELS_PATH.is_file():
    st.error(f"File label tidak ditemukan: {LABELS_PATH}")
    st.stop()

interpreter, input_detail, output_detail, labels = load_model_and_labels(
    str(MODEL_PATH), str(LABELS_PATH)
)

left, right = st.columns([1, 1.05], gap="large")
with left:
    st.markdown("### Pilih foto daun")
    input_mode = st.radio(
        "Sumber foto",
        ("Unggah foto", "Kamera"),
        horizontal=True,
        label_visibility="collapsed",
    )
    if input_mode == "Unggah foto":
        image_file = st.file_uploader(
            "Pilih foto daun stroberi",
            type=("jpg", "jpeg", "png", "webp"),
            help="Gunakan foto dengan daun terlihat jelas.",
        )
    else:
        image_file = st.camera_input("Ambil foto daun stroberi")

    image = None
    if image_file is not None:
        try:
            image = Image.open(io.BytesIO(image_file.getvalue())).convert("RGB")
            st.image(image, caption="Foto yang akan dianalisis", width="stretch")
        except (UnidentifiedImageError, OSError):
            st.error("File ini tidak dapat dibaca sebagai gambar. Coba pilih foto lain.")

with right:
    st.markdown("### Hasil pemeriksaan")
    if image is None:
        st.info("Pilih atau ambil foto daun untuk menampilkan hasil pemeriksaan.")
    else:
        input_height = int(input_detail["shape"][1])
        input_width = int(input_detail["shape"][2])
        resized = tf.image.resize(
            np.asarray(image), (input_height, input_width)
        ).numpy()
        input_tensor = np.expand_dims(resized.astype(np.float32), axis=0)

        with st.spinner("Menganalisis foto..."):
            with INFERENCE_LOCK:
                interpreter.set_tensor(input_detail["index"], input_tensor)
                interpreter.invoke()
                probabilities = interpreter.get_tensor(output_detail["index"])[0]

        if not np.all(np.isfinite(probabilities)):
            st.error("Model menghasilkan nilai yang tidak valid. Coba foto lain.")
        else:
            top_indices = np.argsort(probabilities)[::-1]
            best_index = int(top_indices[0])
            predicted_label = labels[best_index]
            confidence = float(probabilities[best_index])
            disease = INFO_PENYAKIT.get(
                predicted_label,
                {"nama": predicted_label, "saran": "Belum ada saran khusus untuk kategori ini."},
            )

            if confidence >= CONFIDENCE_THRESHOLD:
                st.success("Prediksi cukup meyakinkan untuk dijadikan pemeriksaan awal.")
            else:
                st.warning(
                    "Keyakinan model masih rendah. Coba foto yang lebih fokus dan terang."
                )

            st.subheader(disease["nama"])
            st.metric("Tingkat keyakinan", f"{confidence * 100:.2f}%")
            st.write("**Saran awal**")
            st.write(disease["saran"])

            with st.expander("Lihat skor semua kategori"):
                for index in top_indices:
                    label = labels[int(index)]
                    score = float(probabilities[index])
                    display_name = INFO_PENYAKIT.get(label, {}).get("nama", label)
                    st.caption(f"{display_name} — {score * 100:.2f}%")
                    st.progress(min(max(score, 0.0), 1.0))

st.divider()
st.caption(
    "Untuk hasil yang lebih konsisten, foto satu daun dari jarak dekat dengan pencahayaan merata."
)
