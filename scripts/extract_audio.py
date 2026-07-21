import os
import json
import numpy as np
import librosa
from moviepy import VideoFileClip
import sys
try:
    import site
    for sp in site.getsitepackages():
        cudnn_bin = os.path.join(sp, "nvidia", "cudnn", "bin")
        cublas_bin = os.path.join(sp, "nvidia", "cublas", "bin")
        if os.path.exists(cudnn_bin):
            os.environ["PATH"] = cudnn_bin + ";" + os.environ.get("PATH", "")
            if hasattr(os, 'add_dll_directory'): os.add_dll_directory(cudnn_bin)
        if os.path.exists(cublas_bin):
            os.environ["PATH"] = cublas_bin + ";" + os.environ.get("PATH", "")
            if hasattr(os, 'add_dll_directory'): os.add_dll_directory(cublas_bin)
except:
    pass


import re

TERM_CORRECTIONS = {
    "nrb": "NRP",
    "ftej": "FTEIC",
    "aiso": "ISO",
    "aisi": "ISO/IEC",
    "persekuritif frembo": "Cybersecurity Framework",
    "saya persekuritif": "Cybersecurity",
    "nist-csf": "NIST CSF",
    "alalem gipsik": "LLM Deepseek",
    "alalem": "LLM",
    "gipsik": "generatif",
    "pak takao kamal": "tata kelola keamanan",
    "takao kamal": "tata kelola keamanan",
    "nibus malikom": "Anggraeni Purnama Sari",
}

def apply_term_corrections(text, corrections=TERM_CORRECTIONS):
    sorted_keys = sorted(corrections.keys(), key=len, reverse=True)
    for wrong in sorted_keys:
        pattern = re.compile(re.escape(wrong), re.IGNORECASE)
        text = pattern.sub(corrections[wrong], text)
    return text

def extract_audio(video_path, temp_audio_path, limit_seconds=None):
    try:
        if limit_seconds:
            video_clip = VideoFileClip(video_path).subclipped(0, limit_seconds)
        else:
            video_clip = VideoFileClip(video_path)
            
        audio_clip = video_clip.audio
        if audio_clip is None:
            return False
            
        audio_clip.write_audiofile(temp_audio_path, logger=None)
        video_clip.close()
        return True
    except:
        return False

def extract_acoustic_features(audio_path):
    y, sr = librosa.load(audio_path, sr=16000)
    total_duration = librosa.get_duration(y=y, sr=sr)
    
    if total_duration == 0:
        return {}

    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
    valid_f0 = f0[voiced_flag]
    
    if len(valid_f0) > 0:
        f0_std = float(np.std(valid_f0))
        pitch_range = float(np.percentile(valid_f0, 95) - np.percentile(valid_f0, 5))
    else:
        f0_std, pitch_range = 0.0, 0.0

    non_silent_intervals = librosa.effects.split(y, top_db=30)
    
    speaking_duration = 0.0
    pauses = []
    
    if len(non_silent_intervals) > 0:
        for i in range(len(non_silent_intervals)):
            start, end = non_silent_intervals[i]
            speaking_duration += (end - start) / sr
            
            if i > 0:
                prev_end = non_silent_intervals[i-1][1]
                pause_len = (start - prev_end) / sr
                if pause_len > 0:
                    pauses.append(pause_len)
                    
        if non_silent_intervals[0][0] > 0:
            pauses.append(non_silent_intervals[0][0] / sr)
        if non_silent_intervals[-1][1] < len(y):
            pauses.append((len(y) - non_silent_intervals[-1][1]) / sr)
            
    silence_duration = total_duration - speaking_duration
    silence_ratio = float(silence_duration / total_duration) if total_duration > 0 else 0.0
    avg_pause_duration = float(np.mean(pauses)) if len(pauses) > 0 else 0.0

    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = float(np.mean(zcr))
    
    rms = librosa.feature.rms(y=y)
    rms_var = float(np.var(rms))

    return {
        "f0_std": round(f0_std, 2),
        "pitch_range_hz": round(pitch_range, 2),
        "silence_ratio": round(silence_ratio, 4),
        "avg_pause_duration": round(avg_pause_duration, 2),
        "zcr_mean": round(zcr_mean, 4),
        "rms_var": round(rms_var, 6)
    }

def extract_speech_features(audio_path, initial_prompt=""):
    import torch
    from faster_whisper import WhisperModel

    # Pilih device: GPU (INT8) jika tersedia, fallback ke CPU (INT8)
    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "int8_float16"  # Optimal untuk Ampere (RTX 2050): hemat VRAM, cepat
    else:
        device = "cpu"
        compute_type = "int8"

    print(f"Loading faster-whisper medium on {device} ({compute_type})...")

    try:
        model = WhisperModel(
            "medium",
            device=device,
            compute_type=compute_type,
            download_root=None,  # Default HuggingFace cache
        )
    except Exception as e:
        print(f"Gagal memuat model faster-whisper: {e}")
        return 0, 0, []

    print("Mengeksekusi Transkripsi (faster-whisper)...")
    try:
        segments, info = model.transcribe(
            audio_path,
            language="id",
            task="transcribe",
            beam_size=5,
            word_timestamps=False,  # Chunk-level timestamp sudah cukup
            vad_filter=True,        # Voice Activity Detection — skip silence otomatis
            vad_parameters=dict(min_silence_duration_ms=500),
        )
    except Exception as e:
        print(f"Error saat transkripsi: {e}")
        return 0, 0, []

    transcription = []
    total_words = 0
    total_duration = info.duration if info.duration else 0.0

    long_pauses = 0
    pause_threshold = 2.0
    previous_end = 0.0

    # faster-whisper segments adalah generator — iterasi sekali
    for segment in segments:
        start = segment.start
        end = segment.end

        raw_text = segment.text.strip()
        corrected_text = apply_term_corrections(raw_text)
        words = corrected_text.split()

        segment_data = {
            "start": round(start, 2),
            "end": round(end, 2),
            "text": corrected_text,
            "text_original": raw_text,
            "words": [{"word": w, "start": round(start, 2), "end": round(end, 2)} for w in words]
        }
        transcription.append(segment_data)
        total_words += len(words)

        pause_duration = start - previous_end
        if pause_duration >= pause_threshold and previous_end != 0.0:
            long_pauses += 1

        previous_end = end

    pace_wpm = (total_words / total_duration) * 60 if total_duration > 0 else 0
    return pace_wpm, long_pauses, transcription


def process_audio_pipeline(video_path, output_dir, limit_seconds=None, progress_callback=None):
    os.makedirs(output_dir, exist_ok=True)
    temp_audio = os.path.join(output_dir, "temp_audio.wav")
    audio_output_file = os.path.join(output_dir, "audio_features.json")
    
    if progress_callback: progress_callback(0.1, "Mengekstrak Audio dari Video...")
    if not extract_audio(video_path, temp_audio, limit_seconds):
        raise Exception("Gagal mengekstrak track audio dari video.")
        
    if progress_callback: progress_callback(0.3, "Menghitung Fitur Akustik (Librosa)...")
    acoustic_stats = extract_acoustic_features(temp_audio)
    
    if progress_callback: progress_callback(0.6, "Mentranskripsi dan Menghitung WPM (Whisper)...")
    pace_wpm, long_pauses, transcript = extract_speech_features(temp_audio)
    
    final_output = {
        "acoustic_delivery": acoustic_stats,
        "speech_delivery": {
            "pace_wpm": round(pace_wpm, 2),
            "long_pauses_count": long_pauses
        },
        "transcript": transcript
    }
    
    with open(audio_output_file, 'w') as f:
        json.dump(final_output, f, indent=4)
        
    if os.path.exists(temp_audio):
        os.remove(temp_audio)
        
    if progress_callback: progress_callback(1.0, "Ekstraksi Audio Selesai.")
    return audio_output_file
