import os
import glob
import json
import logging
import subprocess
import sys


# ==============================================================================
# WORKER FUNCTION — dijalankan dalam proses terpisah (subprocess)
# agar tidak bentrok (WinError 127 / DLL clash) dengan PyTorch di proses utama.
# ==============================================================================
def _run_ocr_worker(slides_dir: str, output_json_path: str):
    """
    Entry point untuk worker subprocess OCR.
    Logika mengacu pada notebooks/5.extract_ocr_paddle.ipynb.
    Semua output progress dikirim ke stdout dengan format 'PROGRESS:|pct|pesan'.
    """
    # --- 1. Preload PyTorch DLL terlebih dahulu agar Paddle tidak crash ---
    import ctypes
    torch_lib_dir = os.path.join(
        os.path.dirname(sys.executable), "..", "Lib", "site-packages", "torch", "lib"
    )
    torch_lib_dir = os.path.normpath(torch_lib_dir)
    for dll_name in ["fbgemm.dll", "c10.dll", "torch_cpu.dll", "torch_python.dll"]:
        dll_path = os.path.join(torch_lib_dir, dll_name)
        if os.path.exists(dll_path):
            try:
                ctypes.CDLL(dll_path)
            except Exception:
                pass

    # --- 2. Patch NumPy 2.x compatibility (imgaug pakai np.sctypes yang dihapus di NumPy 2.0) ---
    import numpy as np
    if not hasattr(np, 'sctypes'):
        np.sctypes = {
            'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
            'int': [np.int8, np.int16, np.int32, np.int64],
            'float': [np.float16, np.float32, np.float64],
            'complex': [np.complex64, np.complex128],
            'others': [bool, object, bytes, str]
        }

    # --- 3. Inisialisasi PaddleOCR (GPU) ---
    import paddle
    from paddleocr import PaddleOCR

    logging.getLogger("ppocr").setLevel(logging.ERROR)

    paddle.device.set_device("gpu")
    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="en",
        use_gpu=True,
        enable_mkldnn=False,
        show_log=False,
    )

    # --- 3. Kumpulkan daftar gambar slide ---
    slide_images = sorted(
        glob.glob(os.path.join(slides_dir, "*.jpg"))
        + glob.glob(os.path.join(slides_dir, "*.png"))
    )

    if not slide_images:
        # Tidak ada slide, selesai dengan output kosong
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump([], f)
        sys.exit(0)

    total = len(slide_images)
    ocr_results = []

    # --- 4. Loop ekstraksi per slide (ref: Cell 4 notebook) ---
    for idx, slide_path in enumerate(slide_images):
        file_name = os.path.basename(slide_path)
        try:
            ocr_result = ocr.ocr(slide_path, cls=True)
            extracted_lines = []

            if ocr_result and ocr_result[0]:
                for line in ocr_result[0]:
                    text = line[1][0]
                    extracted_lines.append(text)

            raw_string = "\n".join(extracted_lines)
            ocr_results.append({
                "filename": file_name,
                "extracted_text": raw_string,
                "path": slide_path,
            })
        except Exception as e:
            ocr_results.append({
                "filename": file_name,
                "extracted_text": "",
                "path": slide_path,
                "error": str(e),
            })

        # Kirim progress ke proses utama via stdout
        pct = (idx + 1) / total
        print(f"PROGRESS:|{pct}|Mengekstrak OCR (GPU): {file_name} ({idx+1}/{total})", flush=True)

    # --- 5. Simpan hasil ---
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(ocr_results, f, indent=4, ensure_ascii=False)


# ==============================================================================
# FUNGSI PUBLIK — dipanggil dari app.py / pipeline utama
# ==============================================================================
def extract_ocr_from_slides(slides_dir: str, output_json_path: str, progress_callback=None):
    """
    Ekstrak teks dari kumpulan gambar keyframe slide menggunakan PaddleOCR GPU.
    Worker dijalankan dalam subprocess terpisah agar DLL PyTorch tidak bentrok
    dengan DLL PaddlePaddle (WinError 127).

    Args:
        slides_dir: Direktori berisi gambar slide (.jpg / .png)
        output_json_path: Path file JSON keluaran
        progress_callback: Callable(pct: float, message: str) opsional
    Returns:
        List of dict hasil OCR, atau [] jika gagal
    """
    logging.info(f"Memulai OCR dari: {slides_dir}")

    # Kosongkan GPU cache PyTorch sebelum memanggil Paddle
    try:
        import gc
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    except Exception:
        pass

    # Interpreter mpe_env (hardcode) — Streamlit bisa jalan dari env berbeda
    mpe_python = r"C:\Users\User\miniconda3\envs\mpe_env\python.exe"
    if not os.path.exists(mpe_python):
        mpe_python = sys.executable
        logging.warning(f"mpe_env Python tidak ditemukan, fallback ke: {mpe_python}")

    # Jalankan file ini sendiri sebagai worker subprocess
    this_script = os.path.abspath(__file__)

    try:
        process = subprocess.Popen(
            [mpe_python, this_script, slides_dir, output_json_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

        # Baca stdout secara real-time untuk progress callback
        for line in process.stdout:
            line = line.strip()
            if line.startswith("PROGRESS:|"):
                parts = line.split("|")
                if len(parts) >= 3 and progress_callback:
                    try:
                        pct = float(parts[1])
                        msg = parts[2]
                        progress_callback(pct, msg)
                    except ValueError:
                        pass
            elif line:
                logging.debug(f"[OCR Worker] {line}")

        process.wait()

        if process.returncode != 0:
            stderr_output = process.stderr.read()
            logging.error(f"OCR subprocess gagal dengan kode {process.returncode}")
            if stderr_output:
                logging.error(f"[OCR Worker STDERR]:\n{stderr_output.strip()}")
            return []

    except Exception as e:
        logging.error(f"Gagal memanggil OCR worker: {e}")
        return []

    # Baca dan kembalikan hasil JSON
    if os.path.exists(output_json_path):
        with open(output_json_path, "r", encoding="utf-8") as f:
            ocr_results = json.load(f)
        logging.info(f"OCR selesai: {len(ocr_results)} slide diproses.")
        return ocr_results

    logging.warning("File hasil OCR tidak ditemukan setelah subprocess selesai.")
    return []


# ==============================================================================
# ENTRY POINT — dipanggil saat file ini dijalankan sebagai subprocess worker
# ==============================================================================
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: extract_ocr.py <slides_dir> <output_json_path>", file=sys.stderr)
        sys.exit(1)

    _run_ocr_worker(slides_dir=sys.argv[1], output_json_path=sys.argv[2])
