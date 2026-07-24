# 📜 CNN Image Classification Web App

Aplikasi web interaktif berbasis **Streamlit** dan **Deep Learning (TensorFlow / Keras)** untuk klasifikasi gambar secara *real-time* menggunakan model **MobileNetV2**. Aplikasi ini mendukung pengujian dengan mengunggah gambar kustom maupun menggunakan sampel gambar bawaan.

---

## ✨ Fitur Utama

- ⚡ **Inferensi Real-Time**: Prediksi kelas gambar secara instan beserta persentase *confidence score* dan estimasi waktu latensi inferensi dalam milidetik (`ms`).
- 🖼️ **Dua Metode Input Gambar**:
  1. **Unggah Gambar Baru**: Mendukung format file `JPG`, `JPEG`, `PNG`, dan `WEBP`.
  2. **Sampel Gambar Pengujian**: Tersedia 10 gambar sampel bawaan (Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck).
- 🎨 **Tampilan Adaptif (Dark & Light Mode)**: Desain UI modern dengan ikon *Bootstrap Icons* yang secara otomatis menyesuaikan tingkat kontras pada tema gelap maupun terang.
- 📐 **Mode Normalisasi Input**: Pilihan skala piksel fleksibel (*Raw RGB [0, 255]*, *MobileNetV2 [-1, 1]*, dan *Normalized [0, 1]*).
- 📊 **Visualisasi Distribusi Probabilitas**: Grafik batang (*bar chart*) interaktif dan tabel ringkasan peringkat **Top-5 Prediksi**.
- 🏷️ **Pemetaan Label Kustom**: Kemampuan untuk mengubah dan menyesuaikan nama label kelas secara langsung dari *sidebar*.
- 🎛️ **Ambang Batas Kepercayaan (Confidence Threshold)**: Slider ambang batas untuk menyaring prediksi berisiko rendah.

---

## 🏗️ Informasi Arsitektur Model

- **Backbone:** MobileNetV2 (Pre-trained Feature Extractor)
- **Ukuran Input Citra:** `128 x 128 x 3` (RGB)
- **Format File Model:** `model/cnn_model_best.h5`
- **Lapisan Klasifikasi (Classification Head):**
  - Global Average Pooling 2D
  - Batch Normalization
  - Dense 128 Units (Aktivasi ReLU)
  - Dropout 0.4
  - Dense 10 Units (Aktivasi Softmax)

---

## 📁 Struktur Direktori Project

```text
cnn-streamlit-app/
├── app.py                  # Script aplikasi utama Streamlit
├── requirements.txt        # Daftar dependensi modul Python
├── README.md               # Dokumentasi lengkap project
├── .gitignore              # Konfigurasi file yang diabaikan oleh Git
├── model/
│   └── cnn_model_best.h5   # File bobot model CNN / MobileNetV2 (.h5)
├── samples/                # Folder berisi 10 sampel gambar pengujian
│   ├── sample_airplane.jpg
│   ├── sample_automobile.jpg
│   └── ...
└── utils/
    ├── __init__.py
    └── model_loader.py     # Module konstruksi arsitektur & pemuat bobot model
```

---

## 🚀 Cara Menjalankan Aplikasi Secara Lokal

### 1. Clone Repository
```bash
git clone https://github.com/silvyanarisma/cnn-streamlit-app.git
cd cnn-streamlit-app
```

### 2. Buat & Aktifkan Virtual Environment (Opsional tapi Disarankan)
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Streamlit
```bash
streamlit run app.py
```
Aplikasi akan otomatis terbuka di browser pada alamat `http://localhost:8501`.

---

## ☁️ Deployment ke Streamlit Community Cloud

Aplikasi ini siap di-deploy secara publik melalui **Streamlit Community Cloud**:
1. Fork / Push repository ini ke akun **GitHub** Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan lakukan login dengan akun GitHub.
3. Klik tombol **New app**, pilih repository `cnn-streamlit-app`, tentukan branch `main`, dan set *Main file path* ke `app.py`.
4. Pilih versi Python **3.10** atau **3.11** pada *Advanced settings*, lalu klik **Deploy!**.

---

## 🛠️ Teknologi yang Digunakan

- **[Python 3.10+](https://www.python.org/)** — Bahasa Pemrograman Utama
- **[Streamlit](https://streamlit.io/)** — Framework Web UI Interaktif
- **[TensorFlow / Keras](https://www.tensorflow.org/)** — Framework Machine Learning & Deep Learning
- **[Pillow (PIL)](https://python-pillow.org/)** — Pemrosesan Citra Digital
- **[NumPy](https://numpy.org/) & [Pandas](https://pandas.pydata.org/)** — Pengolahan Data & Vektor
- **[Bootstrap Icons](https://icons.getbootstrap.com/)** — Pustaka Vektor Ikon UI

---

## 📝 Lisensi & Kredit

Dibuat sebagai bagian dari proyek **Artificial Intelligence — Computer Vision / CNN Image Classification**.
