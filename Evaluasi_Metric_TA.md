# Dokumentasi Metrik Evaluasi Ekstraksi Fitur (Pipeline Evaluasi Presentasi)

Dokumen ini berisi spesifikasi metrik evaluasi untuk setiap model ekstraksi fitur dalam sistem penilaian presentasi otomatis. Metrik ini dirancang untuk memvalidasi performa *feature extractor* secara mandiri sebelum fitur tersebut digunakan dalam model regresi akhir.

---

## 1. Modul Visual: MediaPipe (Gaze Tracking)
**Tujuan:** Mengekstraksi perilaku tatapan mata pembicara (Menatap Kamera vs. Tidak).

| Komponen | Spesifikasi |
| :--- | :--- |
| **Model** | MediaPipe Face Mesh / Iris |
| **Metrik Utama** | **F1-Score** |
| **Metrik Pendukung** | Precision, Recall, Confusion Matrix |
| **Ground Truth** | Label biner manual (1: Menatap, 0: Tidak Menatap) per frame/interval. |

### Justifikasi & Alasan:
Dalam skenario presentasi, durasi tatapan ke kamera biasanya jauh lebih dominan daripada durasi melirik catatan, sehingga terjadi ketidakseimbangan kelas (*class imbalance*). Penggunaan **F1-Score** memastikan model dievaluasi secara adil tanpa terpengaruh oleh dominasi salah satu kelas, memberikan keseimbangan antara ketepatan deteksi (*Precision*) dan kemampuan menangkap semua momen melengos (*Recall*).

### Referensi Paper:
* **Zhang, X., et al. (2015).** *MPIIGaze: Real-World Dataset and Deep Appearance-Based Gaze Estimation.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
    * *Catatan:* Paper ini menetapkan standar evaluasi perilaku mata dalam kondisi *real-world* menggunakan metrik yang sensitif terhadap variasi posisi.

---

## 2. Modul Audio: OpenAI Whisper (ASR)
**Tujuan:** Mengonversi ucapan lisan mahasiswa menjadi data teks (transkrip).

| Komponen | Spesifikasi |
| :--- | :--- |
| **Model** | OpenAI Whisper (v3/Large) |
| **Metrik Utama** | **Word Error Rate (WER)** |
| **Metrik Pendukung** | Character Error Rate (CER) |
| **Ground Truth** | Transkrip manual (*Human Transcription*) dari sampel audio. |

### Justifikasi & Alasan:
**WER** adalah metrik standar emas (*de facto standard*) dalam industri dan riset *Automatic Speech Recognition*. Metrik ini secara akurat menghitung jumlah kesalahan substitusi, penghapusan, dan penyisipan kata. Nilai WER yang rendah sangat krusial karena transkrip ini akan menjadi input bagi analisis konten; kesalahan kata teknis akan berdampak fatal pada penilaian relevansi topik.

### Referensi Paper:
* **Radford, A., et al. (2022).** *Robust Speech Recognition via Large-Scale Weak Supervision.* OpenAI Research.
    * *Catatan:* Paper fundamental model Whisper yang menggunakan WER sebagai tolok ukur utama performa model di berbagai bahasa dan kondisi *noise*.

---

## 3. Modul Audio: Librosa (Prosody & Pauses)
**Tujuan:** Mengekstraksi fitur akustik seperti intonasi (pitch) dan deteksi jeda/diam.

| Komponen | Spesifikasi |
| :--- | :--- |
| **Library** | Librosa (Digital Signal Processing) |
| **Metrik Utama** | **Frame-level F1-Score** (untuk Jeda) & **Mean Absolute Error (MAE)** (untuk Pitch) |
| **Ground Truth** | Anotasi manual stempel waktu keheningan (untuk jeda) dan rata-rata intonasi yang dirasakan penilai. |

### Justifikasi & Alasan:
1.  **Frame-level F1-Score:** Digunakan untuk mengevaluasi *Voice Activity Detection* (VAD). Dalam penilaian *Delivery*, jeda yang terlalu singkat atau terlalu lama sangat berpengaruh. Metrik ini memastikan setiap *frame* audio (misal per 10ms) diklasifikasikan dengan benar sebagai 'bicara' atau 'diam'.
2.  **MAE:** Digunakan untuk membandingkan fluktuasi frekuensi (*fundamental frequency/F0*) yang diekstrak Librosa dengan label subjektif konsistensi suara pembicara.

### Referensi Paper:
* **Ryant, N., et al. (2019).** *The Second DIHARD Diarization Challenge: Dataset, task, and baselines.* Interspeech.
    * *Catatan:* Paper ini membahas evaluasi segmentasi audio dan aktivitas suara dalam kondisi yang menantang, merujuk pada penggunaan metrik berbasis error dan F1 untuk deteksi jeda.

---

## Panduan Implementasi Agent Antigravity
1.  **Preprocessing:** Pastikan setiap sampel evaluasi memiliki pasangan file (Hasil Ekstraksi Model vs. Label Manual Ground Truth).
2.  **Kalkulasi:** Gunakan pustaka `scikit-learn` untuk F1/MAE dan `jiwer` untuk kalkulasi WER.
3.  **Reporting:** Agent harus menghasilkan tabel perbandingan performa per video sampel untuk mengidentifikasi apakah ada kondisi tertentu (misal: pencahayaan redup atau suara bising) yang menurunkan performa ekstraktor secara signifikan.
