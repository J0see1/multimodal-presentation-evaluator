import streamlit as st
import time
import os

# Konfigurasi Halaman
st.set_page_config(
    page_title="Evaluator Presentasi Multimodal",
    page_icon="🎓",
    layout="wide"
)

# Judul Utama
st.title("🎓 Sistem Evaluasi Presentasi Akademik Multimodal")
st.markdown("Unggah video presentasi Anda dan masukkan topik untuk mendapatkan penilaian komprehensif berdasarkan aspek visual, dinamika suara, relevansi topik, dan elaborasi materi.")

st.divider()

# Layout 2 Kolom untuk Input
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Input Data")
    # Input Topik (Teks)
    topik = st.text_input("Masukkan Topik Presentasi:", placeholder="Contoh: Mental Health in Online Learning")
    
    # Input Video (File Uploader)
    uploaded_video = st.file_uploader("Unggah Video Presentasi (MP4/MOV)", type=['mp4', 'mov', 'avi'])

with col2:
    st.subheader("2. Pratinjau Video")
    if uploaded_video is not None:
        # Menampilkan video yang diunggah
        st.video(uploaded_video)
    else:
        st.info("Video pratinjau akan muncul di sini setelah diunggah.")

st.divider()

# Tombol Eksekusi
if st.button("🚀 Mulai Evaluasi Presentasi", use_container_width=True):
    if not topik:
        st.error("⚠️ Harap masukkan topik presentasi terlebih dahulu!")
    elif uploaded_video is None:
        st.error("⚠️ Harap unggah video presentasi terlebih dahulu!")
    else:
        # Menyimpan file sementara (Mock)
        temp_dir = "temp"
        os.makedirs(temp_dir, exist_ok=True)
        video_path = os.path.join(temp_dir, uploaded_video.name)
        with open(video_path, "wb") as f:
            f.write(uploaded_video.getbuffer())

        st.success("File dan Topik berhasil diterima! Memulai proses evaluasi...")
        
        # --- PROGRESS BAR SECTION ---
        # Membuat placeholder untuk status teks dan progress bar
        status_text = st.empty()
        progress_bar = st.progress(0)

        # MOCKUP: Simulasi Fase 1 (Visual)
        status_text.markdown("⏳ **Fase 1: Mengekstrak Fitur Visual (Interaksi Mata & Kepala)...**")
        for percent_complete in range(0, 25):
            time.sleep(0.05) # Simulasi waktu komputasi
            progress_bar.progress(percent_complete)
            
        # MOCKUP: Simulasi Fase 2 (Audio)
        status_text.markdown("⏳ **Fase 2: Menganalisis Dinamika Suara (Librosa & Whisper)...**")
        for percent_complete in range(25, 50):
            time.sleep(0.05)
            progress_bar.progress(percent_complete)
            
        # MOCKUP: Simulasi Fase 3 (VLM)
        status_text.markdown("⏳ **Fase 3: Mengekstrak Teks Slide & Mengevaluasi Topik (Mini-InternVL2)...**")
        for percent_complete in range(50, 75):
            time.sleep(0.05)
            progress_bar.progress(percent_complete)
            
        # MOCKUP: Simulasi Fase 4 (Elaborasi Materi)
        status_text.markdown("⏳ **Fase 4: Menghitung Elaborasi Materi & Skoring Akhir...**")
        for percent_complete in range(75, 100):
            time.sleep(0.05)
            progress_bar.progress(percent_complete)
            
        status_text.markdown("✅ **Evaluasi Selesai!**")
        progress_bar.empty() # Sembunyikan progress bar setelah selesai

        # --- HASIL MOCKUP ---
        st.divider()
        st.subheader("📊 Hasil Evaluasi Presentasi")
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(label="Visual Interaction", value="4 / 5", delta="Looking Center: 82%")
        m2.metric(label="Voice Dynamics", value="5 / 5", delta="WPM: 135")
        m3.metric(label="Topic Relevance", value="5 / 5", delta="TF-IDF: 0.45")
        m4.metric(label="Material Elaboration", value="4 / 5", delta="Jaccard: 68%")
        
        # Bersihkan file temp
        os.remove(video_path)
