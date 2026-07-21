import os
import cv2
from skimage.metrics import structural_similarity as ssim

def extract_slide_keyframes(video_path, output_dir, sampling_interval_seconds=1.0, stability_duration=3.0, diff_threshold=0.92, stability_threshold=0.98, progress_callback=None):
    if progress_callback:
        progress_callback(0.0, "Membuka file video...")
        
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_duration = float(frame_count) / float(fps) if fps > 0 else 0
    
    required_stable_checks = int(stability_duration / sampling_interval_seconds)
    
    extracted_frames = []
    last_saved_gray = None
    slide_index = 1
    
    candidate_frame = None
    candidate_gray = None
    candidate_timestamp = 0
    stable_count = 0
    
    current_time_sec = 0.0
    
    while cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_MSEC, current_time_sec * 1000)
        success, frame = cap.read()
        
        if not success: 
            break
            
        if progress_callback and total_duration > 0:
            progress_callback(min(current_time_sec / total_duration, 0.99), f"Memproses detik ke-{current_time_sec:.1f} / {total_duration:.1f}")
            
        gray_curr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_curr = cv2.resize(gray_curr, (320, 180))
        gray_curr_blurred = cv2.GaussianBlur(gray_curr, (5, 5), 0)
        
        if last_saved_gray is None:
            last_saved_gray = gray_curr_blurred
            img_filename = f"slide_{slide_index:03d}_{current_time_sec:.2f}s.jpg"
            img_path = os.path.join(output_dir, img_filename)
            cv2.imwrite(img_path, frame)
            
            extracted_frames.append({
                "slide_number": slide_index,
                "timestamp_sec": current_time_sec,
                "image_path": img_path
            })
            slide_index += 1
            current_time_sec += sampling_interval_seconds
            continue

        score_vs_saved, _ = ssim(last_saved_gray, gray_curr_blurred, full=True, data_range=255)
        
        if score_vs_saved < diff_threshold:
            if candidate_gray is None:
                candidate_frame = frame.copy()
                candidate_gray = gray_curr_blurred
                candidate_timestamp = current_time_sec
                stable_count = 1
            else:
                score_vs_candidate, _ = ssim(candidate_gray, gray_curr_blurred, full=True, data_range=255)
                
                if score_vs_candidate >= stability_threshold:
                    stable_count += 1
                else:
                    candidate_frame = frame.copy()
                    candidate_gray = gray_curr_blurred
                    candidate_timestamp = current_time_sec
                    stable_count = 1
                    
            if stable_count >= required_stable_checks:
                img_filename = f"slide_{slide_index:03d}_{candidate_timestamp:.2f}s.jpg"
                img_path = os.path.join(output_dir, img_filename)
                cv2.imwrite(img_path, candidate_frame)
                
                extracted_frames.append({
                    "slide_number": slide_index,
                    "timestamp_sec": candidate_timestamp,
                    "image_path": img_path
                })
                
                last_saved_gray = candidate_gray
                slide_index += 1
                candidate_gray = None
                stable_count = 0
        else:
            candidate_gray = None
            stable_count = 0

        current_time_sec += sampling_interval_seconds
        
    cap.release()
    
    if progress_callback:
        progress_callback(1.0, f"Selesai! Mengekstrak {len(extracted_frames)} slide keyframes.")
        
    return extracted_frames
