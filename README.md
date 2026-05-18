# Multimodal Presentation Evaluation Model

Sistem analisis performa presentasi siswa menggunakan ekstraksi fitur VLM (Visual Language Model), Audio (Intonasi, Transkrip), dan Visual (Wajah).

## Struktur Folder:
- `data/raw/`: Tempat menaruh video presentasi asli (.mp4)
- `data/processed/`: Hasil ekstraksi sementara (.wav, image frames)
- `notebooks/`: Eksperimen Jupyter Notebook untuk tiap tahapan ekstraksi & evaluasi
- `results/`: Output evaluasi (JSON skor/feedback per siswa)
