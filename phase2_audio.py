import os
import json
import numpy as np
import librosa
from faster_whisper import WhisperModel
from moviepy import VideoFileClip

def extract_audio(video_path, temp_audio_path, limit_seconds=None):
    """Extracts audio from video file to a temporary wav file."""
    print(f"Extracting Audio from {video_path}...")
    try:
        if limit_seconds:
            video_clip = VideoFileClip(video_path).subclipped(0, limit_seconds)
        else:
            video_clip = VideoFileClip(video_path)
            
        audio_clip = video_clip.audio
        if audio_clip is None:
            print("No audio track found in the video.")
            return False
            
        audio_clip.write_audiofile(temp_audio_path, logger=None)
        video_clip.close()
        return True
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return False

def extract_acoustic_features(audio_path):
    """Extracts Intonation/Pitch variance and Energy using Librosa."""
    print("Calculating Acoustic Features (Librosa)...")
    # Load audio (mono, 16kHz for speed)
    y, sr = librosa.load(audio_path, sr=16000)
    
    # 1. Pitch / Intonation (F0)
    # Using YIN algorithm to estimate fundamental frequency
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    
    # Filter out unvoiced frames (silence/noise)
    valid_f0 = f0[voiced_flag]
    
    pitch_variance = float(np.var(valid_f0)) if len(valid_f0) > 0 else 0.0
    pitch_range = float(np.max(valid_f0) - np.min(valid_f0)) if len(valid_f0) > 0 else 0.0
    
    return {
        "pitch_variance": round(pitch_variance, 2),
        "pitch_range_hz": round(pitch_range, 2)
    }

def extract_speech_features(audio_path):
    """Transcribes audio and calculates speaking pace/pauses using Faster-Whisper."""
    print("Transcribing Speech and calculating Pace (Faster-Whisper)...")
    
    # Load tiny model (very fast, requires minimal memory)
    # Switch to 'base' or 'small' for higher transcription accuracy
    model = WhisperModel("tiny", device="cuda", compute_type="float16")
    
    segments, info = model.transcribe(audio_path, beam_size=5, word_timestamps=True)
    
    transcription = []
    total_words = 0
    total_duration = info.duration
    
    long_pauses = 0
    pause_threshold = 2.0 # Detect pauses longer than 2 seconds
    
    previous_end = 0.0
    
    for segment in segments:
        segment_data = {
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
            "words": [{"word": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2)} for w in segment.words]
        }
        transcription.append(segment_data)
        total_words += len(segment.words)
        
        # Calculate Pause between segments
        pause_duration = segment.start - previous_end
        if pause_duration >= pause_threshold and previous_end != 0.0:
            long_pauses += 1
            
        previous_end = segment.end
        
    # Speaking Pace (Words per Minute)
    pace_wpm = (total_words / total_duration) * 60 if total_duration > 0 else 0
    
    return pace_wpm, long_pauses, transcription

def process_audio_pipeline(video_path, output_json, limit_seconds=300):
    """Main function to run Phase 2 extraction."""
    temp_audio = "data/processed/temp_audio.wav"
    
    if not extract_audio(video_path, temp_audio, limit_seconds):
        return
        
    acoustic_stats = extract_acoustic_features(temp_audio)
    pace_wpm, long_pauses, transcript = extract_speech_features(temp_audio)
    
    final_output = {
        "acoustic_delivery": acoustic_stats,
        "speech_delivery": {
            "pace_wpm": round(pace_wpm, 2),
            "long_pauses_count": long_pauses
        },
        "transcript": transcript
    }
    
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(final_output, f, indent=4)
        
    print(f"\nPhase 2 Complete! Audio features saved to {output_json}")
    print(f"Summary: Pitch Var: {acoustic_stats['pitch_variance']:.2f}, WPM: {pace_wpm:.2f}, Pauses: {long_pauses}")
    
    # Cleanup temp file
    if os.path.exists(temp_audio):
        os.remove(temp_audio)

if __name__ == "__main__":
    video_file = "data/raw/Lecture 03 - Edge Detection - UCF CRCV (720p, h264).mp4"
    output_file = "data/processed/audio_features.json"
    
    # Process the first 5 minutes to test pipeline speed
    process_audio_pipeline(video_file, output_file, limit_seconds=300)
