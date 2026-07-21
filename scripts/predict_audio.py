import os
import joblib
import numpy as np

def predict_dinamika_suara(f0_std, pitch_range_hz, silence_ratio, avg_pause, rms_var, zcr_mean):
    """
    Prediksi skor Dinamika Suara (1-5) berdasarkan fitur Audio & Voice.
    """
    # Path absolut berdasarkan lokasi script ini
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "..", "models", "Dinamika_Suara_balanced.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan di {model_path}")
        
    # Load komponen model
    model_obj = joblib.load(model_path)
    model = model_obj['model']
    vt = model_obj['vt']
    scaler = model_obj['scaler']
    
    # 1. Siapkan fitur input
    X_infer = np.array([[f0_std, pitch_range_hz, silence_ratio, avg_pause, rms_var, zcr_mean]], dtype=float)
    
    # 2. Transformasi VarianceThreshold
    X_infer_v = vt.transform(X_infer)
    
    # 3. Scaling
    X_infer_s = scaler.transform(X_infer_v)
    
    # 4. Prediksi
    score = float(model.predict(X_infer_s)[0])
    
    # 5. Pembulatan ke interval 0.5 (seperti 3.0, 3.5, 4.0)
    score = np.ceil(score * 2) / 2
    
    # Clamping skor 1.0 - 5.0
    return max(1.0, min(5.0, score))

if __name__ == "__main__":
    # Test lokal
    print("Testing Predict Audio Dynamics...")
    skor = predict_dinamika_suara(f0_std=15.0, pitch_range_hz=50.0, silence_ratio=0.1, avg_pause=0.5, rms_var=0.02, zcr_mean=0.08)
    print(f"Hasil Skor Audio: {skor}")
