import sys
import os
import glob
import json

def main():
    if len(sys.argv) < 3:
        sys.exit(1)
        
    slides_dir = sys.argv[1]
    output_json_path = sys.argv[2]
    # Preload PyTorch DLLs to prevent WinError 127 clash with PaddlePaddle
    import ctypes
    dlls_to_load = [
        r"C:\Users\User\miniconda3\envs\mpe_env\Lib\site-packages\torch\lib\fbgemm.dll",
        r"C:\Users\User\miniconda3\envs\mpe_env\Lib\site-packages\torch\lib\c10.dll",
        r"C:\Users\User\miniconda3\envs\mpe_env\Lib\site-packages\torch\lib\torch_cpu.dll",
        r"C:\Users\User\miniconda3\envs\mpe_env\Lib\site-packages\torch\lib\torch_python.dll"
    ]
    for dll in dlls_to_load:
        if os.path.exists(dll):
            try:
                ctypes.CDLL(dll)
            except Exception:
                pass

    # Import Paddle secara aman dalam isolated process
    import logging
    logging.getLogger("ppocr").setLevel(logging.ERROR)
    
    from paddleocr import PaddleOCR
    import paddle
    
    # Gunakan GPU secara default
    paddle.device.set_device('gpu')
    ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=True, enable_mkldnn=False, show_log=False)
    
    slide_images = sorted(glob.glob(os.path.join(slides_dir, "*.jpg")) + glob.glob(os.path.join(slides_dir, "*.png")))
    if not slide_images:
        sys.exit(0)
        
    ocr_results = []
    total = len(slide_images)
    
    for idx, image_path in enumerate(slide_images):
        file_name = os.path.basename(image_path)
        
        try:
            result = ocr.ocr(image_path, cls=True)
            extracted_text = []
            if result and result[0]:
                for line in result[0]:
                    extracted_text.append(line[1][0])
            full_text = " ".join(extracted_text)
            ocr_results.append({"slide_file": file_name, "extracted_text": full_text})
        except Exception as e:
            ocr_results.append({"slide_file": file_name, "extracted_text": "", "error": str(e)})
            
        # Kirim sinyal progres ke main process via stdout
        print(f"PROGRESS:|{(idx+1)/total}|Mengekstrak OCR (GPU): Slide {idx+1}/{total}")
        sys.stdout.flush()
        
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(ocr_results, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()
