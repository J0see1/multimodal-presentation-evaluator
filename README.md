# Multimodal Presentation Evaluator

Sistem evaluasi performa presentasi akademik mahasiswa secara otomatis menggunakan pendekatan **multimodal**: analisis visual (kontak mata/gaze), analisis audio (intonasi, kecepatan bicara, jeda), dan analisis konten (relevansi topik & elaborasi materi dari teks slide dan transkrip).

---

## Daftar Isi

1. [Deskripsi Sistem](#deskripsi-sistem)
2. [Lingkungan & Versi yang Digunakan](#lingkungan--versi-yang-digunakan)
3. [Struktur Direktori](#struktur-direktori)
4. [User Guide (Reproduksi Sistem)](#user-guide-reproduksi-sistem)

---

## Deskripsi Sistem

Sistem ini dibangun sebagai Tugas Akhir dengan pipeline evaluasi yang terdiri dari empat aspek utama:

| Aspek                | Metode Ekstraksi                               |
| -------------------- | ---------------------------------------------- |
| **Interaksi Visual** | MediaPipe FaceLandmarker + Haar Cascade        |
| **Dinamika Suara**   | Librosa (Akustik) + Faster-Whisper (Transkrip) |
| **Relevansi Materi** | SBERT + YAKE (Keyphrase)                       |
| **Elaborasi Materi** | SBERT + TF-IDF + Lexical Metrics               |

---

## Lingkungan & Versi yang Digunakan

### Environment Python

| Komponen             | Detail                         |
| -------------------- | ------------------------------ |
| **Package Manager**  | Miniconda 3                    |
| **Nama Environment** | `mpe_env`                      |
| **Versi Python**     | **3.12.13**                    |
| **CUDA Toolkit**     | 11.8 (via `pytorch-cuda=11.8`) |

### Library Utama

| Library                 | Versi         | Kegunaan                                          |
| ----------------------- | ------------- | ------------------------------------------------- |
| `torch` (PyTorch)       | **2.5.1**     | Backend deep learning (GPU/CPU)                   |
| `opencv-python`         | **4.11.0.86** | Pemrosesan frame video & Haar Cascade             |
| `mediapipe`             | **0.10.35**   | Face Landmarker (478 titik landmark wajah & iris) |
| `faster-whisper`        | **1.2.1**     | Transkripsi suara (model: Whisper Medium)         |
| `sentence-transformers` | **5.5.1**     | SBERT untuk semantic similarity (NLP)             |
| `streamlit`             | **1.57.0**    | Antarmuka web aplikasi evaluasi                   |
| `paddleocr`             | **2.9.1**     | Ekstraksi teks dari gambar slide                  |
| `scikit-learn`          | **1.8.0**     | Pelatihan & inferensi model Random Forest         |
| `librosa`               | **0.11.0**    | Ekstraksi fitur akustik (F0, RMS, ZCR)            |
| `yake`                  | **0.4.8**     | Ekstraksi keyphrase berbasis statistik            |
| `scikit-image`          | **0.26.0**    | SSIM untuk deteksi pergantian slide               |
| `numpy`                 | **2.4.6**     | Komputasi numerik                                 |
| `pandas`                | **3.0.3**     | Manajemen data tabular                            |
| `moviepy`               | **2.2.1**     | Ekstraksi track audio dari video                  |
| `joblib`                | **1.5.3**     | Muat/simpan model Machine Learning (`.pkl`)       |

---

## Struktur Direktori

```
multimodal-presentation-evaluator/
│
├── app.py                  # Entry point aplikasi Streamlit
├── requirements.txt        # Daftar dependensi Python
│
├── scripts/                # Semua modul ekstraksi & prediksi
│   ├── extract_gaze.py         # Ekstraksi fitur visual (gaze)
│   ├── extract_audio.py        # Ekstraksi fitur audio & transkripsi
│   ├── extract_slides.py       # Ekstraksi keyframe slide (SSIM)
│   ├── extract_ocr.py          # Ekstraksi teks dari slide (PaddleOCR)
│   ├── extract_nlp.py          # Ekstraksi fitur NLP (SBERT, YAKE)
│   ├── predict_visual.py       # Model prediksi Interaksi Visual
│   ├── predict_audio.py        # Model prediksi Dinamika Suara
│   ├── predict_relevance.py    # Model prediksi Relevansi Materi
│   └── predict_elaboration.py  # Model prediksi Elaborasi Materi
│
├── models/                 # File model terlatih (.pkl) & aset MediaPipe
├── notebooks/              # Jupyter Notebook eksperimen & visualisasi
├── data/                   # Dataset (diabaikan oleh Git)
└── results/                # Output hasil evaluasi (diabaikan oleh Git)
├── dataset/                # Dataset untuk evaluasi
```

---

## User Guide (Reproduksi Sistem)

Panduan ini menjelaskan langkah-langkah untuk menjalankan kembali seluruh sistem dari awal di mesin baru.

### Prasyarat

- Sistem Operasi: **Windows 10/11**
- GPU dengan CUDA-capable (direkomendasikan: NVIDIA, VRAM ≥ 4 GB)
- [Miniconda](https://www.anaconda.com/download/success) sudah terinstal

---

### Langkah 1: Clone Repositori

```bash
git clone https://github.com/<username>/multimodal-presentation-evaluator.git
cd multimodal-presentation-evaluator
```

---

### Langkah 2: Buat dan Aktifkan Environment Conda

```bash
conda create -n mpe_env python=3.12.13 -y
conda activate mpe_env
```

---

### Langkah 3: Instal PyTorch + CUDA (WAJIB Dilakukan Lebih Dulu)

> ⚠️ **Jangan** menginstal PyTorch via `pip install -r requirements.txt`. Instal secara manual terlebih dahulu agar versi CUDA yang sesuai terpilih dengan benar.

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

---

### Langkah 4: Instal Seluruh Dependensi Python

```bash
pip install -r requirements.txt
```

---

### Langkah 5: Download Aset Model MediaPipe

File model Face Landmarker untuk MediaPipe harus diunduh secara manual karena ukurannya besar dan tidak disertakan di repositori.

```bash
# Buat folder models jika belum ada
mkdir models

# Download model Face Landmarker (Float16)
curl -L "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -o models/face_landmarker.task
```

---

### Langkah 6: Siapkan Model Prediksi Machine Learning

File model prediksi (`.pkl`) untuk keempat aspek evaluasi (Visual, Audio, Relevansi, Elaborasi) harus ditempatkan di dalam folder `models/`. Pastikan file-file berikut sudah tersedia:

```
models/
├── face_landmarker.task
├── model_visual.pkl
├── model_audio.pkl
├── model_relevance.pkl
└── model_elaboration.pkl
```

> Jika file `.pkl` belum ada, Anda perlu melatih ulang model menggunakan notebook pelatihan yang tersedia di folder `notebooks/`.

---

### Langkah 7: Jalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka secara otomatis di browser pada alamat `http://localhost:8501`.

---

### Langkah 8: Penggunaan Aplikasi

1. **Isi Deskripsi Topik** — masukkan teks singkat tentang topik presentasi.
2. **Unggah Video** — unggah file rekaman presentasi dalam format `.mp4`.
3. **Pilih Fitur** — centang fitur yang ingin diekstrak (Visual, Audio, Slide, OCR, NLP).
4. **Klik "Mulai Evaluasi Presentasi"** — sistem akan memproses video secara bertahap.
5. **Lihat Hasil Ekstraksi** — ringkasan fitur ditampilkan setelah selesai.
6. **Jalankan Model** — pilih aspek prediksi, atur bobot penilaian (total harus 100%), lalu klik "Jalankan Evaluasi Model".
7. **Skor Akhir** — sistem menampilkan skor per aspek (skala 1–5) dan skor gabungan terbobot.

---

### Troubleshooting Umum

| Masalah                             | Solusi                                                                                                 |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `CUDA out of memory`                | Kurangi beban proses (jalankan Visual & Audio secara terpisah), atau gunakan CPU mode                  |
| `face_landmarker.task not found`    | Pastikan file sudah diunduh ke folder `models/` (Langkah 5)                                            |
| `ModuleNotFoundError`               | Pastikan environment `mpe_env` aktif: `conda activate mpe_env`                                         |
| `PaddleOCR error saat pertama kali` | Model PaddleOCR akan diunduh otomatis saat pertama dijalankan, pastikan koneksi internet tersedia      |
| Transkripsi lambat / error          | Model Whisper Medium (~1.5 GB) diunduh ke cache HuggingFace saat pertama jalan; pastikan storage cukup |
