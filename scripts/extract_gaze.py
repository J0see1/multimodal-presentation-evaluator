import os
import cv2
import json
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def download_model_if_not_exists(model_path="models/face_landmarker.task"):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    if not os.path.exists(model_path):
        print(f"Downloading MediaPipe model to {model_path}...")
        urllib.request.urlretrieve(model_url, model_path)
        print("Download complete!")

def get_iris_position_ratio(face_landmarks, img_w, img_h):
    if len(face_landmarks) < 478:
        return None, None, None, None
    
    def lm(idx):
        return (face_landmarks[idx].x * img_w, face_landmarks[idx].y * img_h)
    
    l_outer = lm(33)
    l_inner = lm(133)
    l_top = lm(159)
    l_bottom = lm(145)
    l_iris = lm(468)
    
    r_inner = lm(362)
    r_outer = lm(263)
    r_top = lm(386)
    r_bottom = lm(374)
    r_iris = lm(473)
    
    l_h_range = l_inner[0] - l_outer[0]
    r_h_range = r_outer[0] - r_inner[0]
    
    h_ratio_l = (l_iris[0] - l_outer[0]) / l_h_range if abs(l_h_range) > 1 else 0.5
    h_ratio_r = (r_iris[0] - r_inner[0]) / r_h_range if abs(r_h_range) > 1 else 0.5
    
    l_v_range = l_bottom[1] - l_top[1]
    r_v_range = r_bottom[1] - r_top[1]
    
    v_ratio_l = (l_iris[1] - l_top[1]) / l_v_range if abs(l_v_range) > 1 else 0.5
    v_ratio_r = (r_iris[1] - r_top[1]) / r_v_range if abs(r_v_range) > 1 else 0.5
    
    return h_ratio_l, h_ratio_r, v_ratio_l, v_ratio_r

def get_eye_aspect_ratio(face_landmarks, img_w, img_h):
    import math
    def lm(idx):
        return (face_landmarks[idx].x * img_w, face_landmarks[idx].y * img_h)
    def dist(a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)
    
    l_ear = (dist(lm(159), lm(145)) + dist(lm(158), lm(153))) / (2 * dist(lm(33), lm(133)))
    r_ear = (dist(lm(386), lm(374)) + dist(lm(385), lm(380))) / (2 * dist(lm(362), lm(263)))
    
    return (l_ear + r_ear) / 2

def get_gaze_direction(face_landmarks, face_blendshapes, head_pose, img_w, img_h):
    iris_ratio_data = {}
    
    ear = get_eye_aspect_ratio(face_landmarks, img_w, img_h)
    iris_ratio_data["ear"] = round(ear, 4)
    
    if ear < 0.18:
        return "Blink (Skipped)", iris_ratio_data
    
    bs = {}
    if face_blendshapes:
        bs = {b.category_name: b.score for b in face_blendshapes}
    
    down_avg = (bs.get('eyeLookDownLeft', 0) + bs.get('eyeLookDownRight', 0)) / 2
    up_avg = (bs.get('eyeLookUpLeft', 0) + bs.get('eyeLookUpRight', 0)) / 2
    look_left_score = (bs.get('eyeLookOutLeft', 0) + bs.get('eyeLookInRight', 0)) / 2
    look_right_score = (bs.get('eyeLookOutRight', 0) + bs.get('eyeLookInLeft', 0)) / 2
    vertical_score = down_avg - up_avg
    
    pitch, yaw, roll = head_pose
    
    h_ratio_l, h_ratio_r, v_ratio_l, v_ratio_r = get_iris_position_ratio(
        face_landmarks, img_w, img_h
    )
    has_ipr = h_ratio_l is not None
    avg_h_ratio = 0.5
    avg_v_ratio = 0.5
    if has_ipr:
        avg_h_ratio = (h_ratio_l + h_ratio_r) / 2
        avg_v_ratio = (v_ratio_l + v_ratio_r) / 2
        iris_ratio_data["h_ratio_avg"] = round(avg_h_ratio, 4)
        iris_ratio_data["v_ratio_avg"] = round(avg_v_ratio, 4)
    
    if down_avg > 0.45 and pitch < -4:
        return "Down (Reading Notes)", iris_ratio_data
    if down_avg > 0.55:
        return "Down (Reading Notes)", iris_ratio_data
    if look_left_score > 0.45:
        return "Left", iris_ratio_data
    if look_right_score > 0.45:
        return "Right (Looking at Slides)", iris_ratio_data
    
    if has_ipr:
        if avg_v_ratio > 0.60:
            return "Down (Reading Notes)", iris_ratio_data
        if avg_h_ratio > 0.65:
            return "Left", iris_ratio_data
        if avg_h_ratio > 0.55 and look_left_score > 0.25:
            return "Left", iris_ratio_data
        if avg_h_ratio < 0.35:
            return "Right (Looking at Slides)", iris_ratio_data
        if avg_h_ratio < 0.45 and look_right_score > 0.25:
            return "Right (Looking at Slides)", iris_ratio_data
            
    if not has_ipr:
        if vertical_score > 0.30 and pitch < -5:
            return "Down (Reading Notes)", iris_ratio_data
        if look_left_score > 0.40:
            return "Left", iris_ratio_data
        if look_right_score > 0.40:
            return "Right (Looking at Slides)", iris_ratio_data
            
    return "Center (Looking at Audience/Camera)", iris_ratio_data

def is_real_face(face_crop_bgr, skin_ratio_threshold=0.10, min_skin_variance=300):
    h, w = face_crop_bgr.shape[:2]
    if h < 40 or w < 40:
        return False

    hsv = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0,  20, 60], dtype=np.uint8)
    upper1 = np.array([15, 160, 255], dtype=np.uint8)
    lower2 = np.array([165, 20, 60], dtype=np.uint8)
    upper2 = np.array([180, 160, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    skin_mask = cv2.bitwise_or(mask1, mask2)

    total_pixels = h * w
    skin_ratio = np.sum(skin_mask > 0) / total_pixels if total_pixels > 0 else 0

    if skin_ratio < skin_ratio_threshold:
        return False

    skin_pixels = face_crop_bgr[skin_mask > 0]
    if len(skin_pixels) < 50:
        return False

    skin_variance = sum(np.var(skin_pixels[:, c].astype(float)) for c in range(3))
    return skin_variance >= min_skin_variance

def extract_visual_features(video_path, output_dir, sample_rate_hz=1, progress_callback=None, save_annotation_crops=True):
    download_model_if_not_exists("models/face_landmarker.task")
    
    annotation_dir = os.path.join(output_dir, 'faces')
    if save_annotation_crops:
        os.makedirs(annotation_dir, exist_ok=True)

    
    base_options = python.BaseOptions(model_asset_path='models/face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"Failed to open video: {video_path}")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_interval = int(fps / sample_rate_hz)
    frame_count = 0
    results_data = []

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame_count += 1
        
        # Call progress callback if provided
        if progress_callback and frame_count % fps == 0:
            progress_callback(min(1.0, frame_count / total_frames))
            
        if frame_count % frame_interval != 0: continue

        timestamp_sec = frame_count / fps
        frame_data = {"timestamp_sec": round(timestamp_sec, 2), "face_detected": False, "gaze_direction": "None"}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))

        if len(faces) > 0:
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            for face_rect in faces:
                x, y, w, h = face_rect
                padding = max(30, int(w * 0.5))
                y_start, y_end = max(0, y - padding), min(frame.shape[0], y + h + padding)
                x_start, x_end = max(0, x - padding), min(frame.shape[1], x + w + padding)

                face_crop = frame[y_start:y_end, x_start:x_end]
                if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                    continue

                if not is_real_face(face_crop):
                    continue

                crop_h, crop_w = face_crop.shape[:2]
                face_crop_upscaled = cv2.resize(face_crop, (crop_w * 4, crop_h * 4), interpolation=cv2.INTER_CUBIC)

                if save_annotation_crops:
                    ts_str = f"{timestamp_sec:.1f}".replace('.', '_')
                    crop_path = os.path.join(annotation_dir, f"frame_{ts_str}s.jpg")
                    cv2.imwrite(crop_path, face_crop_upscaled)

                frame_rgb = cv2.cvtColor(face_crop_upscaled, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                try:
                    detection_result = detector.detect(mp_image)
                    if len(detection_result.face_landmarks) > 0:
                        face_landmarks = detection_result.face_landmarks[0]
                        face_blendshapes = detection_result.face_blendshapes[0] if detection_result.face_blendshapes else []

                        pitch, yaw, roll = 0.0, 0.0, 0.0
                        if detection_result.facial_transformation_matrixes and len(detection_result.facial_transformation_matrixes) > 0:
                            transform_matrix = detection_result.facial_transformation_matrixes[0]
                            rot_matrix = transform_matrix[:3, :3]
                            euler_angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_matrix)
                            pitch, yaw, roll = euler_angles

                        img_h_crop, img_w_crop = frame_rgb.shape[:2]
                        gaze, iris_ratio = get_gaze_direction(
                            face_landmarks, face_blendshapes,
                            (pitch, yaw, roll), img_w_crop, img_h_crop
                        )
                        frame_data["face_detected"] = True
                        frame_data["gaze_direction"] = gaze

                        iris_dict = {}
                        if face_blendshapes:
                            target_shapes = [
                                'eyeLookOutLeft', 'eyeLookInLeft',
                                'eyeLookOutRight', 'eyeLookInRight',
                                'eyeLookUpLeft', 'eyeLookUpRight',
                                'eyeLookDownLeft', 'eyeLookDownRight'
                            ]
                            for b in face_blendshapes:
                                if b.category_name in target_shapes:
                                    iris_dict[b.category_name] = round(float(b.score), 4)

                        frame_data["raw_features"] = {
                            "head_pitch": round(float(pitch), 2),
                            "head_yaw": round(float(yaw), 2),
                            "head_roll": round(float(roll), 2),
                            "iris_blendshapes": iris_dict,
                            "iris_position_ratio": iris_ratio
                        }
                        break
                except Exception as e:
                    pass

        results_data.append(frame_data)

    cap.release()
    try: detector.close()
    except: pass
    
    # Calculate aggregated features
    durasi_center_gaze = 0
    frekuensi_center_gaze = 0
    was_center = False
    
    for d in results_data:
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
            
    total_frames = len(results_data)
    durasi_ratio = durasi_center_gaze / total_frames if total_frames > 0 else 0
    frekuensi_ratio = frekuensi_center_gaze / total_frames if total_frames > 0 else 0

    aggregated_features = {
        "durasi_center_gaze_ratio": durasi_ratio,
        "frekuensi_center_gaze_ratio": frekuensi_ratio
    }
    
    output_data = {
        "time_series": results_data,
        "aggregated_features": aggregated_features
    }

    if progress_callback:
        progress_callback(1.0)

    return output_data

def process_video_visuals(video_path, output_dir=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    if output_dir is None:
        # Save to data/testing-dataset/processed/<video_name>/
        output_dir = os.path.join("data", "testing-dataset", "processed", video_name)
        
    os.makedirs(output_dir, exist_ok=True)
    visual_output = os.path.join(output_dir, "visual_features.json")
    
    # If already exists, you might want to skip or overwrite. We overwrite here for simplicity.
    results = extract_visual_features(video_path, output_dir, sample_rate_hz=2)
    
    with open(visual_output, 'w') as f:
        json.dump(results, f, indent=4)
        
    return visual_output
