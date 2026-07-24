import os
import time
from PIL import Image
import numpy as np
import streamlit as st
import pandas as pd

# Import custom model loader
from utils.model_loader import load_cnn_model, preprocess_image

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="CNN Image Classification",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS & CDN Icon Library (Bootstrap Icons)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    @import url('https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css');

    /* Header & Sub-header (Uses Streamlit's native --text-color CSS variable) */
    .main-header {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 0.4rem;
        line-height: 1.2;
        color: var(--text-color, inherit) !important;
    }
    .sub-header {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
        font-size: 1rem;
        margin-bottom: 1.8rem;
        font-weight: 400;
        color: var(--text-color, inherit) !important;
        opacity: 0.8 !important;
    }

    /* Prediction Card - Translucent Glass Card matching both Dark & Light Themes */
    .prediction-card {
        background: rgba(2, 132, 199, 0.06) !important;
        border: 1px solid rgba(2, 132, 199, 0.2) !important;
        border-left: 6px solid #0284c7 !important;
        border-radius: 12px !important;
        padding: 20px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05) !important;
        margin-bottom: 20px !important;
    }
    .confidence-badge {
        font-size: 1.8rem !important;
        font-weight: 800 !important;
        color: #0284c7 !important;
    }
    .class-name {
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        color: var(--text-color, inherit) !important;
    }
    .stProgress > div > div > div > div {
        background-color: #0284c7 !important;
    }
    .bi {
        margin-right: 6px;
        color: #0284c7 !important;
    }

    /* Banner Notification Box (st.info) - Adaptive Contrast */
    [data-testid="stAlert"] {
        border-radius: 8px !important;
        backdrop-filter: blur(8px) !important;
        background-color: rgba(2, 132, 199, 0.1) !important;
        border: 1px solid rgba(2, 132, 199, 0.3) !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        color: var(--text-color, inherit) !important;
        font-weight: 400 !important;
    }

    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] b {
        color: #0284c7 !important; /* Rich Cobalt Blue - High Contrast in both Dark & Light modes */
        font-weight: 700 !important;
    }

    [data-testid="stAlert"] svg {
        fill: #0284c7 !important;
        color: #0284c7 !important;
        stroke: #0284c7 !important;
    }
</style>
""", unsafe_allow_html=True)

# Default 10-class labels
DEFAULT_CLASSES = [
    "Airplane (Index 0)",
    "Automobile (Index 1)",
    "Bird (Index 2)",
    "Cat (Index 3)",
    "Deer (Index 4)",
    "Dog (Index 5)",
    "Frog (Index 6)",
    "Horse (Index 7)",
    "Ship (Index 8)",
    "Truck (Index 9)"
]

# ---------------------------------------------------------
# Sidebar Controls & Settings
# ---------------------------------------------------------
st.sidebar.markdown('### <i class="bi bi-gear-fill"></i> Pengaturan & Model', unsafe_allow_html=True)

model_path = "model/cnn_model_best.h5"

# Load Model with Progress Indicator
try:
    with st.sidebar.status("Memuat Model CNN...", expanded=False) as status:
        model = load_cnn_model(model_path)
        status.update(label="Model Berhasil Dimuat", state="complete")
except Exception as e:
    st.sidebar.error(f"Gagal memuat model: {e}")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.markdown('#### <i class="bi bi-sliders"></i> Preprocessing & Normalisasi', unsafe_allow_html=True)
norm_mode = st.sidebar.selectbox(
    "Mode Skala Pixel Input:",
    options=["Raw RGB [0, 255]", "MobileNetV2 [-1, 1]", "Normalized [0, 1]"],
    index=0,
    help="Pilih mode skala pixel sesuai dengan metode training model Anda."
)

st.sidebar.markdown("---")
st.sidebar.markdown('#### <i class="bi bi-tags-fill"></i> Pemetaan Label Kelas', unsafe_allow_html=True)

# Class Label Editor in Sidebar
use_custom_labels = st.sidebar.checkbox("Gunakan Label Kustom", value=False)
if use_custom_labels:
    class_labels = []
    for i in range(10):
        label = st.sidebar.text_input(f"Index {i}", value=DEFAULT_CLASSES[i], key=f"cls_{i}")
        class_labels.append(label)
else:
    class_labels = DEFAULT_CLASSES

st.sidebar.markdown("---")
st.sidebar.markdown('#### <i class="bi bi-speedometer2"></i> Threshold', unsafe_allow_html=True)
min_confidence = st.sidebar.slider("Minimum Confidence (%)", min_value=0, max_value=100, value=10, step=5)

st.sidebar.markdown("---")
with st.sidebar.expander("Informasi Arsitektur Model"):
    st.markdown("""
    - **Backbone:** MobileNetV2
    - **Ukuran Input:** `128 x 128 x 3` (RGB)
    - **Format File:** `model/cnn_model_best.h5`
    - **Fitur Tambahan:** Global Average Pooling, Batch Normalization, Dense 128 (ReLU), Dropout 0.4, Softmax (10 Output).
    """)

# ---------------------------------------------------------
# Main Page Header
# ---------------------------------------------------------
st.markdown('<div class="main-header">CNN Image Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Klasifikasi citra berbasis model Convolutional Neural Network.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Input Selection Section
# ---------------------------------------------------------
st.markdown('### <i class="bi bi-upload"></i> Pilih Metode Input Gambar', unsafe_allow_html=True)
input_mode = st.radio(
    "Pilih Sumber Gambar:",
    options=["Unggah Gambar Baru", "Sampel Gambar Pengujian"],
    horizontal=True,
    label_visibility="collapsed"
)

input_image = None
image_source_name = ""

if input_mode == "Unggah Gambar Baru":
    uploaded_file = st.file_uploader("Pilih file gambar dari komputer Anda (JPG, JPEG, PNG, WEBP):", type=["jpg", "jpeg", "png", "webp"], key="file_uploader_main")
    if uploaded_file is not None:
        try:
            input_image = Image.open(uploaded_file)
            image_source_name = uploaded_file.name
        except Exception as e:
            st.error(f"Gagal membaca file gambar: {e}")
else:
    sample_folder = "samples"
    sample_dict = {
        "Airplane": "sample_airplane.jpg",
        "Automobile": "sample_automobile.jpg",
        "Bird": "sample_bird.jpg",
        "Cat": "sample_cat.jpg",
        "Deer": "sample_deer.jpg",
        "Dog": "sample_dog.jpg",
        "Frog": "sample_frog.jpg",
        "Horse": "sample_horse.jpg",
        "Ship": "sample_ship.jpg",
        "Truck": "sample_truck.jpg"
    }
    
    # Filter available sample files
    available_samples = {k: v for k, v in sample_dict.items() if os.path.exists(os.path.join(sample_folder, v))}
    
    if available_samples:
        selected_sample_label = st.selectbox(
            f"Pilih Gambar Sampel:",
            list(available_samples.keys()),
            key="sample_selector_10_user_edited"
        )
        if selected_sample_label:
            sample_filename = available_samples[selected_sample_label]
            sample_path = os.path.join(sample_folder, sample_filename)
            if os.path.exists(sample_path):
                input_image = Image.open(sample_path)
                image_source_name = sample_filename
    else:
        st.warning("Tidak ada file sampel yang ditemukan di folder samples/.")

# ---------------------------------------------------------
# Prediction & Inference Section
# ---------------------------------------------------------
if input_image is not None:
    st.markdown("---")
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.markdown('### <i class="bi bi-image"></i> Preview Gambar Input', unsafe_allow_html=True)
        st.image(input_image, use_container_width=True, caption=f"File Aktif: {image_source_name}")
        
        # Image details expander
        with st.expander("Detail Metadata Gambar"):
            st.write(f"**Nama File:** `{image_source_name}`")
            st.write(f"**Ukuran Asli:** `{input_image.size[0]} x {input_image.size[1]}` pixel")
            st.write(f"**Mode Warna:** `{input_image.mode}`")
            st.write(f"**Ukuran Input Model:** `128 x 128` pixel (Auto-resized)")
            st.write(f"**Mode Normalisasi:** `{norm_mode}`")

    with col2:
        st.markdown('### <i class="bi bi-bar-chart-line-fill"></i> Hasil Prediksi CNN', unsafe_allow_html=True)

        # Preprocessing & Normalization
        img_batch = preprocess_image(input_image, target_size=(128, 128))
        if norm_mode == "MobileNetV2 [-1, 1]":
            img_batch = (img_batch / 127.5) - 1.0
        elif norm_mode == "Normalized [0, 1]":
            img_batch = img_batch / 255.0

        # Run inference
        with st.spinner("Mengolah gambar & menjalankan inferensi..."):
            start_time = time.time()
            predictions = model.predict(img_batch, verbose=0)[0]
            inference_time = (time.time() - start_time) * 1000

        top_class_idx = int(np.argmax(predictions))
        top_confidence = float(predictions[top_class_idx]) * 100
        top_class_label = class_labels[top_class_idx]

        # Display Top-1 Prediction Card
        st.markdown(f"""
        <div class="prediction-card">
            <div style="font-size: 0.9rem; color: #666; text-transform: uppercase; letter-spacing: 1px;">Prediksi Tertinggi (Index {top_class_idx})</div>
            <div class="class-name">{top_class_label}</div>
            <div class="confidence-badge">{top_confidence:.2f}% <span style="font-size:1rem; font-weight: normal; color:#666;">Confidence</span></div>
            <div style="font-size: 0.85rem; color: #888; margin-top: 6px;"><i class="bi bi-clock-history"></i> Waktu Inferensi: {inference_time:.1f} ms | File: <b>{image_source_name}</b> | Index Raw: <b>{top_class_idx}</b></div>
        </div>
        """, unsafe_allow_html=True)

        if top_confidence < min_confidence:
            st.warning(f"Tingkat kepercayaan ({top_confidence:.1f}%) di bawah ambang batas minimum ({min_confidence}%).")

        # Display Probability Breakdown Bar Chart & Table
        st.markdown('### <i class="bi bi-graph-up-arrow"></i> Distribusi Probabilitas (10 Kelas)', unsafe_allow_html=True)
        
        df_probs = pd.DataFrame({
            "Index": [f"Index {i}" for i in range(10)],
            "Label Kelas": class_labels,
            "Probabilitas (%)": [p * 100 for p in predictions]
        }).sort_values(by="Probabilitas (%)", ascending=False).reset_index(drop=True)

        # Bar chart
        st.bar_chart(df_probs.set_index("Label Kelas")["Probabilitas (%)"], color="#0284c7")

        # Top-5 Ranked Table
        with st.expander("Ringkasan Peringkat Top-5 (Beserta Index Raw)"):
            st.table(df_probs.head(5).style.format({"Probabilitas (%)": "{:.2f}%"}))

else:
    st.info("Silakan pilih **Unggah Gambar Baru** untuk menguji foto sendiri, atau **Sampel Gambar Pengujian** di atas.")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #888; font-size: 0.85rem;'>Artificial Intelligence Project — CNN Image Classification Streamlit App</div>", unsafe_allow_html=True)
