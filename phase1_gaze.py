import cv2
import json
import os
import math
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def get_gaze_direction(face_landmarks, frame_w, frame_h):
    """
    Very basic heuristic for gaze direction using eye landmarks.
    """
    # Key landmarks: nose tip (1), left eye center (159), right eye center (386)
    nose_x = face_landmarks[1].x * frame_w
    left_eye_x = face_landmarks[159].x * frame_w
    right_eye_x = face_landmarks[386].x * frame_w
    
    eye_dist = abs(right_eye_x - left_eye_x)
    if eye_dist == 0:
        return "Unknown"
        
    nose_to_left = abs(nose_x - left_eye_x)
    ratio = nose_to_left / eye_dist
    
    # Tunable thresholds
    if ratio < 0.35:
        return "Right (Looking at Slides)"
    elif ratio > 0.65:
        return "Left"
    else:
        return "Center (Looking at Audience/Camera)"

def extract_visual_features(video_path, output_json_path, sample_rate_hz=1):
    print(f"Extracting visual features from: {video_path}")
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return False

    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        min_face_detection_confidence=0.1,  
        min_face_presence_confidence=0.1,
        min_tracking_confidence=0.1
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Load OpenCV Haar cascade for robust small face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
        
    frame_interval = int(fps / sample_rate_hz)
    frame_count = 0
    results_data = []
    
    detected_count = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        frame_count += 1
        
        # Process only at requested sample rate
        if frame_count % frame_interval != 0:
            continue
            
        timestamp_sec = frame_count / fps
        
        frame_data = {
            "timestamp_sec": round(timestamp_sec, 2),
            "face_detected": False,
            "gaze_direction": "None"
        }

        # 1. Detect candidate faces with Haar Cascades
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
        
        if len(faces) > 0:
            # Take the largest face
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            x, y, w, h = faces[0]
            
            # Crop with padding
            padding = max(30, int(w * 0.5))
            y_start = max(0, y - padding)
            y_end = min(frame.shape[0], y + h + padding)
            x_start = max(0, x - padding)
            x_end = min(frame.shape[1], x + w + padding)
            
            face_crop = frame[y_start:y_end, x_start:x_end]
            
            if face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
                # Upscale 4x so MediaPipe can see the tiny features
                crop_h, crop_w = face_crop.shape[:2]
                face_crop_upscaled = cv2.resize(face_crop, (crop_w * 4, crop_h * 4), interpolation=cv2.INTER_CUBIC)
                
                # 2. Extract Landmarks with MediaPipe Let
                frame_rgb = cv2.cvtColor(face_crop_upscaled, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                
                try:
                    detection_result = detector.detect(mp_image)
                    if len(detection_result.face_landmarks) > 0:
                        face_landmarks = detection_result.face_landmarks[0]
                        up_h, up_w = face_crop_upscaled.shape[:2]
                        
                        frame_data["face_detected"] = True
                        frame_data["gaze_direction"] = get_gaze_direction(face_landmarks, up_w, up_h)
                        detected_count += 1
                except Exception as e:
                    pass
        
        results_data.append(frame_data)
        
        if len(results_data) % 60 == 0:
            print(f"Processed {timestamp_sec:.2f} seconds of video... (Faces found so far: {detected_count})")

    cap.release()
    try:
        detector.close()
    except:
        pass
    
    # Summary Statistics
    total_frames = len(results_data)
    center_count = sum(1 for d in results_data if d["gaze_direction"] == "Center (Looking at Audience/Camera)")
    
    summary = {
        "total_analyzed_frames": total_frames,
        "total_faces_detected": detected_count,
        "percent_looking_center": round((center_count / total_frames * 100) if total_frames > 0 else 0, 2)
    }
    
    final_output = {
        "summary": summary,
        "time_series": results_data
    }
    
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w') as f:
        json.dump(final_output, f, indent=4)
        
    print(f"\nExtraction complete! Data saved to: {output_json_path}")
    print(f"Summary: {summary}")
    return True

if __name__ == "__main__":
    if not os.path.exists("face_landmarker.task"):
        print("Error: face_landmarker.task model file missing. Please download it.")
    else:
        video_file = "data/raw/Lecture 03 - Edge Detection - UCF CRCV (720p, h264).mp4"
        output_file = "data/processed/visual_features.json"
        # Sampling at 2 FPS
        import sys
        
        # Override extract_visual_features locally to limit to 5 mins
        original_extract = extract_visual_features
        def extract_visual_features_5min(video_path, output_json_path, sample_rate_hz=1):
            print(f"Extracting visual features from: {video_path}")
            
            if not os.path.exists(video_path):
                print(f"Error: Video file not found at {video_path}")
                return False

            base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.1,  
                min_face_presence_confidence=0.1,
                min_tracking_confidence=0.1
            )
            detector = vision.FaceLandmarker.create_from_options(options)

            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0: fps = 30
                
            frame_interval = int(fps / sample_rate_hz)
            frame_count = 0
            results_data = []
            
            detected_count = 0
            # Limit to 5 minutes (300 seconds)
            max_frames = 300 * fps
            
            while cap.isOpened() and frame_count < max_frames:
                success, frame = cap.read()
                if not success:
                    break
                    
                frame_count += 1
                
                if frame_count % frame_interval != 0:
                    continue
                    
                timestamp_sec = frame_count / fps
                
                frame_data = {
                    "timestamp_sec": round(timestamp_sec, 2),
                    "face_detected": False,
                    "gaze_direction": "None"
                }

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
                
                if len(faces) > 0:
                    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                    x, y, w, h = faces[0]
                    
                    padding = max(30, int(w * 0.5))
                    y_start = max(0, y - padding)
                    y_end = min(frame.shape[0], y + h + padding)
                    x_start = max(0, x - padding)
                    x_end = min(frame.shape[1], x + w + padding)
                    
                    face_crop = frame[y_start:y_end, x_start:x_end]
                    
                    if face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
                        crop_h, crop_w = face_crop.shape[:2]
                        face_crop_upscaled = cv2.resize(face_crop, (crop_w * 4, crop_h * 4), interpolation=cv2.INTER_CUBIC)
                        
                        frame_rgb = cv2.cvtColor(face_crop_upscaled, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                        
                        try:
                            detection_result = detector.detect(mp_image)
                            if len(detection_result.face_landmarks) > 0:
                                face_landmarks = detection_result.face_landmarks[0]
                                up_h, up_w = face_crop_upscaled.shape[:2]
                                
                                frame_data["face_detected"] = True
                                frame_data["gaze_direction"] = get_gaze_direction(face_landmarks, up_w, up_h)
                                detected_count += 1
                        except Exception as e:
                            pass
                
                results_data.append(frame_data)
                
                if len(results_data) % 60 == 0:
                    print(f"Processed {timestamp_sec:.2f} seconds of video... (Faces found so far: {detected_count})")

            cap.release()
            try:
                detector.close()
            except:
                pass
            
            total_frames = len(results_data)
            center_count = sum(1 for d in results_data if d["gaze_direction"] == "Center (Looking at Audience/Camera)")
            
            summary = {
                "total_analyzed_frames": total_frames,
                "total_faces_detected": detected_count,
                "percent_looking_center": round((center_count / total_frames * 100) if total_frames > 0 else 0, 2)
            }
            
            final_output = {
                "summary": summary,
                "time_series": results_data
            }
            
            os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
            with open(output_json_path, 'w') as f:
                json.dump(final_output, f, indent=4)
                
            print(f"\nExtraction complete! Data saved to: {output_json_path}")
            print(f"Summary: {summary}")
            return True

        extract_visual_features_5min(video_file, output_file, sample_rate_hz=2)
