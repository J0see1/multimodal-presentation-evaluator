import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import sys
import json
import gc
import time
import shutil

# Pastikan folder scripts bisa diimport
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from scripts.extract_gaze import extract_visual_features
from scripts.extract_audio import process_audio_pipeline
from scripts.extract_slides import extract_slide_keyframes
from scripts.extract_ocr import extract_ocr_from_slides
from scripts.extract_nlp import extract_nlp_features
from scripts.predict_visual import predict_interaksi_visual
from scripts.predict_audio import predict_dinamika_suara
from scripts.predict_relevance import predict_relevansi_materi
from scripts.predict_elaboration import predict_elaborasi_materi

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Multimodal Presentation Evaluator",
    page_icon="🎓",
    layout="wide"
)

# --- Fungsi Bantuan ---
def save_uploaded_file(uploaded_file, save_dir):
    try:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        file_path = os.path.join(save_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return file_path
    except Exception as e:
        st.error(f"Gagal menyimpan file: {e}")
        return None

# --- UI Utama ---
st.title("🎓 Evaluator Presentasi Akademik (Multimodal)")
st.markdown("""
Sistem ini akan mengevaluasi rekaman presentasi Anda berdasarkan fitur **Visual** (Kontak mata/Gaze), 
**Audio** (Kecepatan, Jeda, Intonasi), dan **Konten** (Kesesuaian dengan topik).
""")

st.divider()

# --- Area Input (Kiri) & Status (Kanan) ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("1. Masukkan Data Presentasi")
    
    # 1. Input Topic
    topic_input = st.text_input(
        "Deskripsi Topik Presentasi", 
        placeholder="Contoh: Pengembangan website pembelajaran keamanan web berbasis AI...",
    )
    
    # 2. Upload Video
    uploaded_video = st.file_uploader("Unggah Video Presentasi (.mp4)", type=['mp4'])
    
    # 3. Direktori Penyimpanan
    upload_dir = "data/uploads"
    
    # --- LOGIKA AUTO-CLEANUP UI ---
    if 'last_uploaded_name' not in st.session_state:
        st.session_state['last_uploaded_name'] = None

    if uploaded_video is not None:
        # Jika video baru saja diunggah / berbeda dari sesi terakhir
        if st.session_state['last_uploaded_name'] != uploaded_video.name:
            st.session_state['last_uploaded_name'] = uploaded_video.name
            if 'processing' in st.session_state:
                st.session_state['processing'] = False
            if 'predicting' in st.session_state:
                st.session_state['predicting'] = False
    else:
        # Jika video dihapus (silang ditekan)
        st.session_state['last_uploaded_name'] = None
        if 'processing' in st.session_state:
            st.session_state['processing'] = False
        if 'predicting' in st.session_state:
            st.session_state['predicting'] = False
    # ---------------------------
    
    st.markdown("**Pilih Fitur yang Akan Dievaluasi:**")
    run_visual = st.checkbox("Visual (Gaze & Kedipan)", value=False)
    run_audio = st.checkbox("Audio (Kecepatan, Jeda & Transkripsi)", value=False)
    run_slide = st.checkbox("Slide (Keyframe Extraction)", value=False)
    run_ocr = st.checkbox("OCR (Ekstraksi Teks Slide)", value=False)
    run_nlp = st.checkbox("NLP (Relevansi Topik & Elaborasi)", value=False)
    
with col2:
    st.subheader("2. Status Sistem")
    
    # Validasi Input
    if not uploaded_video:
        st.warning("Menunggu unggahan video...")
    elif not topic_input.strip():
        st.warning("Deskripsi topik presentasi belum diisi.")
    else:
        st.success("Data lengkap. Siap diproses!")
        
        # Simpan file ke storage lokal
        st.write("---")
        with st.spinner("Menyimpan video..."):
            video_name = os.path.splitext(uploaded_video.name)[0]
            specific_upload_dir = os.path.join(upload_dir, video_name)
            saved_path = save_uploaded_file(uploaded_video, specific_upload_dir)
            
        if saved_path:
            st.info(f"📁 Tersimpan di: `{saved_path}`")
            
            # Tombol Proses
            process_btn = st.button("🚀 Mulai Evaluasi Presentasi", use_container_width=True, type="primary")
            
            if process_btn:
                # =========================================================
                # DI SINI LOGIKA EKSTRAKSI AKAN DIJALANKAN NANTINYA
                # =========================================================
                st.session_state['processing'] = True
                st.session_state['predicting'] = False
                st.session_state['saved_path'] = saved_path
                
if 'processing' in st.session_state and st.session_state['processing']:
    st.divider()
    st.subheader("🔄 Proses Evaluasi Berjalan")
    
    # Tempatkan widget sebelum masuk logika ekstraksi
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Dynamic step calculation
    total_steps = sum([run_visual, run_audio, run_slide, run_ocr, run_nlp])
    if total_steps == 0:
        st.warning("⚠️ Tidak ada fitur yang dipilih untuk dievaluasi.")
        st.session_state['processing'] = False
        st.stop()
        
    current_step = 0
    total_start_time = time.time()
    
    # --- STEP 1: VISUAL ---
    if run_visual:
        current_step += 1
        status_text.text(f"[{current_step}/{total_steps}] Mengekstrak Fitur Visual (Gaze & Kedipan)...")
        start_time_vis = time.time()
        output_dir = os.path.dirname(saved_path)
        visual_output = os.path.join(output_dir, "visual_features.json")
        
        if os.path.exists(visual_output):
            st.info(f"⏩ Ekstraksi Visual dilewati (sudah ada data di `{visual_output}`).")
        else:
            try:
                def update_progress_visual(pct):
                    base_pct = (current_step - 1) / total_steps
                    progress_bar.progress(base_pct + (pct * (1 / total_steps)))
                    
                results = extract_visual_features(saved_path, output_dir, sample_rate_hz=2, progress_callback=update_progress_visual, save_annotation_crops=True)
                duration_vis = time.time() - start_time_vis
                results["execution_time_seconds"] = duration_vis
                with open(visual_output, "w") as f:
                    json.dump(results, f, indent=4)
                st.write(f"✅ Ekstraksi Visual selesai dalam {duration_vis:.1f} detik! Data tersimpan di: `{visual_output}`")
            except Exception as e:
                st.error(f"Gagal mengekstrak fitur visual: {e}")
            
        progress_bar.progress(current_step / total_steps)
        gc.collect() # 🧹 Safety Net: Bebaskan sisa memori OpenCV/Mediapipe
    
    # --- STEP 2: AUDIO ---
    if run_audio:
        current_step += 1
        status_text.text(f"[{current_step}/{total_steps}] Mengekstrak Fitur Audio & Transkripsi (Whisper)...")
        start_time_aud = time.time()
        output_dir = os.path.dirname(saved_path)
        audio_output = os.path.join(output_dir, "audio_features.json")
        
        if os.path.exists(audio_output):
            st.info(f"⏩ Ekstraksi Audio dilewati (sudah ada data di `{audio_output}`).")
        else:
            try:
                def update_progress_audio(pct, message):
                    status_text.text(f"[{current_step}/{total_steps}] {message}")
                    base_pct = (current_step - 1) / total_steps
                    progress_bar.progress(base_pct + (pct * (1 / total_steps)))
                    
                audio_output = process_audio_pipeline(
                    video_path=saved_path,
                    output_dir=output_dir,
                    progress_callback=update_progress_audio
                )
                duration_aud = time.time() - start_time_aud
                if os.path.exists(audio_output):
                    with open(audio_output, "r", encoding="utf-8") as f:
                        aud_res = json.load(f)
                    aud_res["execution_time_seconds"] = duration_aud
                    with open(audio_output, "w", encoding="utf-8") as f:
                        json.dump(aud_res, f, indent=4)
                st.write(f"✅ Ekstraksi Audio selesai dalam {duration_aud:.1f} detik! Data tersimpan di: `{audio_output}`")
            except Exception as e:
                st.error(f"Gagal mengekstrak fitur audio: {e}")
            
        progress_bar.progress(current_step / total_steps)
        gc.collect() # 🧹 Safety Net: Bebaskan sisa memori PyTorch/Whisper
    
    # --- STEP 3: SLIDE ---
    if run_slide:
        current_step += 1
        status_text.text(f"[{current_step}/{total_steps}] Mengekstrak Keyframes Slide (SSIM)...")
        start_time_sld = time.time()
        output_dir = os.path.dirname(saved_path)
        slides_output_dir = os.path.join(output_dir, "slides")
        slides_json = os.path.join(output_dir, "slide_features.json")
        
        if os.path.exists(slides_json) and os.path.exists(slides_output_dir):
            st.info(f"⏩ Ekstraksi Slide dilewati (sudah ada data di `{slides_json}`).")
        else:
            try:
                def update_progress_slide(pct, message):
                    status_text.text(f"[{current_step}/{total_steps}] {message}")
                    base_pct = (current_step - 1) / total_steps
                    progress_bar.progress(base_pct + (pct * (1 / total_steps)))
                    
                extracted_slides = extract_slide_keyframes(
                    video_path=saved_path,
                    output_dir=slides_output_dir,
                    progress_callback=update_progress_slide
                )
                duration_sld = time.time() - start_time_sld
                # Save metadata
                with open(slides_json, "w", encoding="utf-8") as f:
                    json.dump(extracted_slides, f, indent=4)
                st.write(f"✅ Ekstraksi Slide selesai dalam {duration_sld:.1f} detik! {len(extracted_slides)} slide tersimpan di: `{slides_output_dir}`")
            except Exception as e:
                st.error(f"Gagal mengekstrak fitur slide: {e}")
            
        progress_bar.progress(current_step / total_steps)
        gc.collect() # 🧹 Safety Net: Bebaskan sisa memori OpenCV SSIM
        
    # --- STEP 4: OCR ---
    if run_ocr:
        current_step += 1
        status_text.text(f"[{current_step}/{total_steps}] Mengekstrak Teks dari Slide (OCR)...")
        start_time_ocr = time.time()
        
        output_dir = os.path.dirname(saved_path)
        slides_output_dir = os.path.join(output_dir, "slides")
        ocr_json = os.path.join(output_dir, "paddle_ocr_feature.json")
        
        if os.path.exists(ocr_json):
            st.info(f"⏩ Ekstraksi OCR dilewati (sudah ada data di `{ocr_json}`).")
        else:
            try:
                if not os.path.exists(slides_output_dir):
                    st.warning("⚠️ Folder slides tidak ditemukan. Harap jalankan ekstraksi Slide terlebih dahulu.")
                else:
                    def update_progress_ocr(pct, message):
                        status_text.text(f"[{current_step}/{total_steps}] {message}")
                        base_pct = (current_step - 1) / total_steps
                        progress_bar.progress(base_pct + (pct * (1 / total_steps)))
                        
                    ocr_results = extract_ocr_from_slides(
                        slides_dir=slides_output_dir,
                        output_json_path=ocr_json,
                        progress_callback=update_progress_ocr
                    )
                    duration_ocr = time.time() - start_time_ocr
                    if os.path.exists(ocr_json):
                        with open(ocr_json, "r", encoding="utf-8") as f:
                            ocr_res = json.load(f)
                        ocr_res.append({"execution_time_seconds": duration_ocr})
                        with open(ocr_json, "w", encoding="utf-8") as f:
                            json.dump(ocr_res, f, indent=4, ensure_ascii=False)
                    st.write(f"✅ Ekstraksi OCR selesai dalam {duration_ocr:.1f} detik! Data tersimpan di: `{ocr_json}`")
            except Exception as e:
                st.error(f"Gagal mengekstrak OCR: {e}")
                
        progress_bar.progress(current_step / total_steps)
        gc.collect() # 🧹 Safety Net: Bebaskan sisa memori PaddleOCR
    
    
    # --- STEP 5: NLP ---
    if run_nlp:
        current_step += 1
        status_text.text(f"[{current_step}/{total_steps}] Mengekstrak Fitur NLP (SBERT & KeyBERT)...")
        start_time_nlp = time.time()
        
        output_dir = os.path.dirname(saved_path)
        nlp_json = os.path.join(output_dir, "nlp_features.json")
        
        if os.path.exists(nlp_json):
            st.info(f"⏩ Ekstraksi NLP dilewati (sudah ada data di `{nlp_json}`).")
        else:
            try:
                def update_progress_nlp(pct, message):
                    status_text.text(f"[{current_step}/{total_steps}] {message}")
                    base_pct = (current_step - 1) / total_steps
                    progress_bar.progress(base_pct + (pct * (1 / total_steps)))
                    
                # Pastikan audio dan OCR ada jika mau jalan
                nlp_results = extract_nlp_features(
                    output_dir=output_dir,
                    topic_input=topic_input,
                    progress_callback=update_progress_nlp
                )
                duration_nlp = time.time() - start_time_nlp
                nlp_results["execution_time_seconds"] = duration_nlp
                with open(nlp_json, "w", encoding="utf-8") as f:
                    json.dump(nlp_results, f, indent=4)
                st.write(f"✅ Ekstraksi NLP selesai dalam {duration_nlp:.1f} detik! Data tersimpan di: `{nlp_json}`")
            except Exception as e:
                import traceback
                error_msg = traceback.format_exc()
                st.error(f"Gagal mengekstrak fitur NLP: {e}")
                st.code(error_msg, language='python')
                st.stop() # Stop execution to prevent clearing the error via st.rerun()
                
        progress_bar.progress(current_step / total_steps)
        gc.collect() # 🧹 Safety Net

    # Reset status processing, masuk ke phase extraction_done
    st.session_state['processing'] = False
    st.session_state['extraction_done'] = True
    st.session_state['total_duration'] = time.time() - total_start_time
    st.rerun()

if st.session_state.get('extraction_done'):
    st.divider()
    saved_path = st.session_state.get('saved_path', '')
    if not saved_path:
        st.warning("Path video hilang. Silakan unggah ulang.")
        st.stop()
        
    output_dir = os.path.dirname(saved_path)
    durasi_ratio = 0.0
    frekuensi_ratio = 0.0
    ad = {}
    sd = {}
    full_text = ""
    
    st.markdown("### 📊 Ringkasan Hasil Ekstraksi Fitur")
    st.info("Seluruh fitur multimodal telah berhasil diekstrak dari video Anda. Anda dapat melihat detail fiturnya di bawah ini:")
    
    if run_visual:
        visual_output = os.path.join(output_dir, "visual_features.json")
        if os.path.exists(visual_output):
            with open(visual_output, 'r', encoding='utf-8') as f:
                vdata = json.load(f)
            time_series = vdata.get('time_series', []) if isinstance(vdata, dict) else vdata
            
            if isinstance(vdata, dict) and "aggregated_features" in vdata:
                durasi_ratio = vdata["aggregated_features"].get("durasi_center_gaze_ratio", 0)
                frekuensi_ratio = vdata["aggregated_features"].get("frekuensi_center_gaze_ratio", 0)
            else:
                durasi_center_gaze = 0
                frekuensi_center_gaze = 0
                was_center = False
                for d in time_series:
                    if d.get('face_detected', False):
                        gaze = d.get('gaze_direction')
                        is_center = ('Center' in gaze or 'Forward' in gaze)
                        if is_center:
                            durasi_center_gaze += 1
                            if not was_center:
                                frekuensi_center_gaze += 1
                            was_center = True
                        else:
                            was_center = False
                    else:
                        was_center = False
                total_frames = len(time_series)
                durasi_ratio = durasi_center_gaze / total_frames if total_frames > 0 else 0
                frekuensi_ratio = frekuensi_center_gaze / total_frames if total_frames > 0 else 0
                
            with st.expander("👁️ Fitur Visual (Gaze & Wajah)", expanded=True):
                valid_frames = sum(1 for frame in time_series if frame.get('face_detected'))
                st.write(f"- **Total Frame Wajah Terdeteksi:** {valid_frames}")
                st.write(f"- **Durasi Center Gaze (Rasio):** {durasi_ratio:.2%}")
                st.write(f"- **Frekuensi Center Gaze (Rasio):** {frekuensi_ratio:.2%}")

    if run_audio:
        audio_output = os.path.join(output_dir, "audio_features.json")
        if os.path.exists(audio_output):
            with open(audio_output, 'r', encoding='utf-8') as f:
                adata = json.load(f)
                
            ad = adata.get('acoustic_delivery', {})
            sd = adata.get('speech_delivery', {})
            transcript_data = adata.get('transcript', [])
            if isinstance(transcript_data, list):
                full_text = " ".join([seg.get('text', '') for seg in transcript_data])
                
            with st.expander("🎙️ Fitur Audio & Teks", expanded=True):
                st.write(f"- **F0 Std (Intonasi):** {ad.get('f0_std', 0):.2f}")
                st.write(f"- **RMS Var (Energi):** {ad.get('rms_var', 0):.4f}")
                st.write(f"- **Pace (WPM):** {sd.get('pace_wpm', 0):.1f}")
                short_text = full_text[:150] + "..." if len(full_text) > 150 else full_text
                st.write(f"- **Transkripsi Singkat:** {short_text}")

    if run_slide:
        slides_json = os.path.join(output_dir, "slide_features.json")
        if os.path.exists(slides_json):
            with open(slides_json, 'r', encoding='utf-8') as f:
                sdata = json.load(f)
            with st.expander("🖼️ Fitur Slide (Keyframes)", expanded=True):
                st.write(f"- **Total Slide Ekstrak:** {len(sdata)}")
                if len(sdata) > 0:
                    cols = st.columns(min(3, len(sdata)))
                    for i in range(min(3, len(sdata))):
                        with cols[i]:
                            slide = sdata[i]
                            if os.path.exists(slide['image_path']):
                                st.image(slide['image_path'], caption=f"Slide {slide['slide_number']} ({slide['timestamp_sec']:.1f}s)", use_container_width=True)

    if run_ocr:
        ocr_json = os.path.join(output_dir, "paddle_ocr_feature.json")
        if os.path.exists(ocr_json):
            with open(ocr_json, 'r', encoding='utf-8') as f:
                odata = json.load(f)
            with st.expander("📝 Fitur OCR (Teks Slide)", expanded=True):
                st.write(f"- **Total Slide dengan Teks Ekstrak:** {len(odata)}")
                if len(odata) > 0:
                    sample = odata[0]
                    st.code(sample.get('extracted_text', ''), language='text')


    if run_nlp:
        nlp_json = os.path.join(output_dir, "nlp_features.json")
        if os.path.exists(nlp_json):
            with open(nlp_json, 'r', encoding='utf-8') as f:
                ndata = json.load(f)
            with st.expander("🧠 Fitur NLP (Topik & Elaborasi)", expanded=True):
                st.markdown("**Relevansi Topik:**")
                st.write(f"- **Topic Similarity:** {ndata.get('topic_similarity', 0):.4f}")
                st.write(f"- **Abstract Slide Similarity:** {ndata.get('abstract_slide_similarity', 0):.4f}")
                st.write(f"- **Topic Deviation Rate:** {ndata.get('topic_deviation_rate', 0):.4f}")
                st.markdown("**Elaborasi Materi:**")
                st.write(f"- **Expansion Ratio:** {ndata.get('expansion_ratio', 0):.4f}")
                st.write(f"- **Redundancy Ratio:** {ndata.get('redundancy_ratio', 0):.4f}")
                st.write(f"- **Type Token Ratio:** {ndata.get('type_token_ratio', 0):.4f}")
                st.write(f"- **Global Coherence:** {ndata.get('global_coherence', 0):.4f}")
                st.write(f"- **Coverage Score:** {ndata.get('coverage_score', 0):.4f}")
                st.write(f"- **Novelty Rate:** {ndata.get('novelty_rate', 0):.4f}")

    st.markdown("---")
    st.subheader("🤖 Evaluasi Model Machine Learning")

    st.write("Pilih aspek mana saja yang ingin diprediksi berdasarkan fitur yang telah diekstrak:")
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("**Delivery**")
        opt_visual = st.checkbox("Prediksi Interaksi Visual", value=run_visual, disabled=not run_visual)
        opt_audio = st.checkbox("Prediksi Dinamika Suara", value=run_audio, disabled=not run_audio)
    with col_p2:
        st.markdown("**Content**")
        opt_rel = st.checkbox("Prediksi Relevansi Materi", value=run_nlp, disabled=not run_nlp)
        opt_elab = st.checkbox("Prediksi Elaborasi Materi", value=run_nlp, disabled=not run_nlp)

    st.markdown(" ")
    with st.expander("⚙️ Kustomisasi Bobot Penilaian (Opsional)", expanded=False):
        st.write("Atur bobot (dalam persen) untuk perhitungan Skor Akhir (gabungan dari 4 aspek).")
        col_w1, col_w2, col_w3, col_w4 = st.columns(4)
        with col_w1:
            w_vis = st.number_input("Interaksi Visual (%)", min_value=0, max_value=100, value=20, step=5)
        with col_w2:
            w_aud = st.number_input("Dinamika Suara (%)", min_value=0, max_value=100, value=20, step=5)
        with col_w3:
            w_rel = st.number_input("Relevansi Materi (%)", min_value=0, max_value=100, value=30, step=5)
        with col_w4:
            w_elab = st.number_input("Elaborasi Materi (%)", min_value=0, max_value=100, value=30, step=5)
            
        total_w = w_vis + w_aud + w_rel + w_elab
        valid_weight = total_w == 100
        if not valid_weight:
            st.error(f"Total bobot saat ini: {total_w}%. Total bobot harus tepat 100%!")
        else:
            st.success("Bobot valid (100%).")

    if not st.session_state.get('predicting'):
        btn_disabled = not valid_weight
        if st.button("🚀 Jalankan Evaluasi Model Sekarang", type="primary", use_container_width=True, disabled=btn_disabled):
            st.session_state['predicting'] = True
            st.session_state['opt_visual'] = opt_visual
            st.session_state['opt_audio'] = opt_audio
            st.session_state['opt_rel'] = opt_rel
            st.session_state['opt_elab'] = opt_elab
            st.session_state['weights'] = {
                'Visual': w_vis / 100.0,
                'Audio': w_aud / 100.0,
                'Relevansi': w_rel / 100.0,
                'Elaborasi': w_elab / 100.0
            }
            st.rerun()
            
    if st.session_state.get('predicting'):
        with st.spinner("Memproses prediksi model machine learning..."):
            start_time_pred = time.time()
            final_scores_dict = {}
            
            # Predict Visual
            if st.session_state.get('opt_visual') and run_visual:
                try:
                    visual_score = predict_interaksi_visual(durasi_ratio, frekuensi_ratio)
                    final_scores_dict['Interaksi_Visual'] = visual_score
                except Exception as e:
                    st.warning(f"Gagal memprediksi skor Interaksi Visual: {e}")

            # Predict Audio
            if st.session_state.get('opt_audio') and run_audio:
                try:
                    f0_std = ad.get('f0_std', 0)
                    pitch_range_hz = ad.get('pitch_range_hz', 0)
                    silence_ratio = ad.get('silence_ratio', 0)
                    avg_pause = ad.get('avg_pause_duration', 0)
                    rms_var = ad.get('rms_var', 0)
                    zcr_mean = ad.get('zcr_mean', 0)
                    audio_score = predict_dinamika_suara(f0_std, pitch_range_hz, silence_ratio, avg_pause, rms_var, zcr_mean)
                    final_scores_dict['Dinamika_Suara'] = audio_score
                except Exception as e:
                    st.warning(f"Gagal memprediksi skor Dinamika Suara: {e}")
                    
            # Predict NLP (Relevansi & Elaborasi)
            if (st.session_state.get('opt_rel') or st.session_state.get('opt_elab')) and run_nlp:
                nlp_json = os.path.join(output_dir, "nlp_features.json")
                if os.path.exists(nlp_json):
                    with open(nlp_json, 'r', encoding='utf-8') as f:
                        ndata = json.load(f)
                        
                    if st.session_state.get('opt_rel'):
                        try:
                            rel_score = predict_relevansi_materi(
                                ndata.get('topic_similarity', 0), 
                                ndata.get('keyphrase_overlap', 0),
                                ndata.get('abstract_slide_similarity', 0),
                                ndata.get('topic_deviation_rate', 0)
                            )
                            final_scores_dict['Relevansi_Materi'] = rel_score
                        except Exception as e:
                            st.warning(f"Gagal memprediksi skor Relevansi Materi: {e}")
                            
                    if st.session_state.get('opt_elab'):
                        try:
                            elab_score = predict_elaborasi_materi(
                                ndata.get('global_coherence', 0),
                                ndata.get('coverage_score', 0), 
                                ndata.get('redundancy_ratio', 0),
                                ndata.get('expansion_ratio', 0),
                                ndata.get('type_token_ratio', 0),
                                ndata.get('novelty_rate', 0)
                            )
                            final_scores_dict['Elaborasi_Materi'] = elab_score
                        except Exception as e:
                            st.warning(f"Gagal memprediksi skor Elaborasi Materi: {e}")
            
            # Tampilkan Hasil Individu
            if len(final_scores_dict) > 0:
                st.markdown("### 📊 Hasil Prediksi per Aspek")
                cols = st.columns(len(final_scores_dict))
                idx = 0
                for k, v in final_scores_dict.items():
                    with cols[idx]:
                        st.metric(label=k.replace('_', ' '), value=f"{v:.1f} / 5.0")
                    idx += 1
            
            # Hitung Weighted Final Scoring
            st.markdown("---")
            st.markdown("### 🏆 Final Weighted Scoring")
            
            # Cek apakah keempat aspek diprediksi
            required_keys = ['Interaksi_Visual', 'Dinamika_Suara', 'Relevansi_Materi', 'Elaborasi_Materi']
            has_all_aspects = all(k in final_scores_dict for k in required_keys)
            
            if has_all_aspects and 'weights' in st.session_state:
                weights = st.session_state['weights']
                w_vis = weights['Visual']
                w_aud = weights['Audio']
                w_rel = weights['Relevansi']
                w_elab = weights['Elaborasi']
                
                # Hitung skor terbobot
                score_vis = final_scores_dict['Interaksi_Visual'] * w_vis
                score_aud = final_scores_dict['Dinamika_Suara'] * w_aud
                score_rel = final_scores_dict['Relevansi_Materi'] * w_rel
                score_elab = final_scores_dict['Elaborasi_Materi'] * w_elab
                
                final_score = score_vis + score_aud + score_rel + score_elab
                
                st.success(f"### Skor Akhir Presentasi: {final_score:.2f} / 5.0")
                st.info(
                    f"**Rincian Kustomisasi Bobot:**\n"
                    f"- **Visual ({w_vis*100:.0f}%)** = {score_vis:.2f}\n"
                    f"- **Audio ({w_aud*100:.0f}%)** = {score_aud:.2f}\n"
                    f"- **Relevansi ({w_rel*100:.0f}%)** = {score_rel:.2f}\n"
                    f"- **Elaborasi ({w_elab*100:.0f}%)** = {score_elab:.2f}"
                )
                
                final_scores_dict['Final_Overall_Score'] = final_score
                final_scores_dict['Weights_Used'] = weights
                
                duration_pred = time.time() - start_time_pred
                final_scores_dict["execution_time_seconds"] = duration_pred
                st.info(f"⏱️ Waktu total proses prediksi: {duration_pred:.2f} detik")
            else:
                st.warning("⚠️ Untuk menghitung Skor Akhir Berbobot, Anda harus memprediksi keempat aspek di atas terlebih dahulu.")
            
            # Save final scores
            if len(final_scores_dict) > 0:
                final_scores_json = os.path.join(output_dir, "final_scores.json")
                with open(final_scores_json, 'w', encoding='utf-8') as f:
                    json.dump(final_scores_dict, f, indent=4)
                st.caption(f"💾 Hasil prediksi & skor akhir telah disimpan ke: `{final_scores_json}`")
                
            if st.button("🔄 Ulangi Evaluasi Presentasi Baru", use_container_width=True):
                st.session_state.clear()
                st.rerun()
