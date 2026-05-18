"""
generate_gaze_annotation_template.py

Script untuk menghasilkan template anotasi gaze tracking dalam format CSV.
Jalankan dari direktori root project:
  python3 scripts/generate_gaze_annotation_template.py

Output:
  data/evaluations/video-gaze/<video_name>_annotation_template.csv
"""

import os
import json
import csv
import sys

# ── Konfigurasi ───────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR  = os.path.join(BASE_DIR, 'data', 'testing-dataset', 'processed')
OUTPUT_DIR     = os.path.join(BASE_DIR, 'data', 'evaluations', 'video-gaze')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Label mapping ─────────────────────────────────────────────────────────────
# Untuk membantu annotator, tampilkan prediksi model dalam bentuk teks sederhana
GAZE_TO_BINARY = {
    "Center (Looking at Audience/Camera)": 1,
    "Down (Reading Notes)"               : 0,
    "Left"                               : 0,
    "Right (Looking at Slides)"          : 0,
    "Blink (Skipped)"                    : None,   # mata berkedip, skip
    "None"                               : None,   # wajah tidak terdeteksi
}

def generate_template(video_name, features_json_path, crops_dir):
    """
    Membaca visual_features.json dan menghasilkan CSV template anotasi.
    Kolom:
      - no              : nomor urut
      - timestamp_sec   : waktu frame dalam detik
      - frame_file      : nama file gambar crop (untuk dilihat annotator)
      - face_detected   : apakah wajah terdeteksi oleh model
      - model_prediction: prediksi gaze model (teks lengkap)
      - model_binary    : prediksi biner model (1=menatap, 0=tidak, -=skip)
      - ground_truth    : [KOSONG] diisi annotator (1=menatap, 0=tidak)
      - notes           : [KOSONG] catatan opsional annotator
    """
    with open(features_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    time_series = data.get('time_series', [])
    summary     = data.get('summary', {})

    output_csv = os.path.join(OUTPUT_DIR, f"{video_name}_annotation_template.csv")

    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        # ── Header ────────────────────────────────────────────────────────────
        writer.writerow([
            'no',
            'timestamp_sec',
            'frame_file',
            'face_detected',
            'model_prediction',
            'model_binary',
            'ground_truth',   # ← DIISI ANNOTATOR
            'notes'           # ← OPSIONAL
        ])

        # ── Rows: hanya frame yang terdeteksi wajahnya ────────────────────────
        row_num = 1
        for frame in time_series:
            if not frame.get('face_detected', False):
                continue   # skip frame tanpa wajah

            ts  = frame['timestamp_sec']
            ts_str = f"{ts:.1f}".replace('.', '_')
            crop_fname = f"frame_{ts_str}s.jpg"
            crop_exists = os.path.isfile(os.path.join(crops_dir, crop_fname))

            gaze   = frame.get('gaze_direction', 'None')
            binary = GAZE_TO_BINARY.get(gaze, None)

            writer.writerow([
                row_num,
                ts,
                crop_fname if crop_exists else f"[BELUM ADA] {crop_fname}",
                'Ya',
                gaze,
                binary if binary is not None else '-',
                '',   # ground_truth — diisi annotator
                ''    # notes
            ])
            row_num += 1

    print(f"✓ Template berhasil dibuat  : {output_csv}")
    print(f"  Total frame wajah         : {row_num - 1}")
    print(f"  Summary model             : {summary}")
    return output_csv


if __name__ == '__main__':
    # Auto-detect video folders dari processed/
    if not os.path.isdir(PROCESSED_DIR):
        print(f"[!] Folder processed tidak ditemukan: {PROCESSED_DIR}")
        sys.exit(1)

    video_dirs = [
        d for d in os.listdir(PROCESSED_DIR)
        if os.path.isdir(os.path.join(PROCESSED_DIR, d))
    ]

    if not video_dirs:
        print("[!] Belum ada folder video di data/testing-dataset/processed/")
        print("    Jalankan dulu pipeline visual feature extraction (Cell 2.1.x)")
        print("    lalu jalankan script ini kembali.")
        sys.exit(1)

    for vname in video_dirs:
        video_processed_dir = os.path.join(PROCESSED_DIR, vname)
        features_json = os.path.join(video_processed_dir, 'visual_features.json')
        crops_dir = os.path.join(video_processed_dir, 'faces')

        if not os.path.isfile(features_json):
            print(f"[SKIP] {vname}: visual_features.json belum ada")
            continue

        print(f"\nGenerating template for: {vname}")
        generate_template(vname, features_json, crops_dir)

    print("\nSelesai. Buka file CSV di atas dengan Excel/LibreOffice Calc untuk mulai anotasi.")
