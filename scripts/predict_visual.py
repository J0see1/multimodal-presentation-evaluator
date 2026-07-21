import os
import joblib
import numpy as np

def predict_interaksi_visual(durasi_ratio, frekuensi_ratio):
    """
    Prediksi skor Interaksi Visual (1-5) berdasarkan fitur Gaze.
    """
    # Path absolut berdasarkan lokasi script ini
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "..", "models", "Interaksi_Visual_balanced.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan di {model_path}")
        
    # Load komponen model
    model_obj = joblib.load(model_path)
    model = model_obj['model']
    vt = model_obj['vt']
    scaler = model_obj['scaler']
    
    # 1. Siapkan fitur input
    X_infer = np.array([[durasi_ratio, frekuensi_ratio]], dtype=float)
    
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
    print("Testing Predict Visual Interaction...")
    # Contoh data simulasi
    skor = predict_interaksi_visual(durasi_ratio=0.85, frekuensi_ratio=0.75)
    print(f"Hasil Skor Visual: {skor}")
