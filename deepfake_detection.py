"""
=============================================================
Deepfake Audio Detection - UPGRADED Version
=============================================================
50 features | 3 models compared | Data augmentation | SHAP
Run this ONCE to train and save the best model for the web app.
=============================================================
"""
import os, sys, warnings
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import shap
import joblib
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[INFO] XGBoost not installed. Using GradientBoosting fallback.")
    print("       To install: pip install xgboost\n")

# =============================================================
# FEATURE NAMES (50 total)
# =============================================================
def get_feature_names():
    names = []
    for i in range(1, 14): names.append(f"MFCC_{i}_mean")
    for i in range(1, 14): names.append(f"MFCC_{i}_std")
    for i in range(1, 13): names.append(f"Chroma_{i}")
    for i in range(1, 8):  names.append(f"SpectContrast_{i}")
    names += ["ZCR", "SpectCentroid", "SpectBandwidth", "SpectRolloff", "RMS_Energy"]
    return names

# =============================================================
# STEP 2: UPGRADED FEATURE EXTRACTION (50 features)
# =============================================================
def extract_features_from_signal(y, sr):
    """
    Extracts 50 audio features from a raw signal.
    WHY 50? MFCCs alone miss spectral patterns that separate real vs fake.
    """
    feats = []

    # 1. MFCCs mean + std (26 features) — vocal tract shape + variability
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats.extend(np.mean(mfccs, axis=1))
    feats.extend(np.std(mfccs, axis=1))

    # 2. Chroma (12 features) — pitch / musical note distribution
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats.extend(np.mean(chroma, axis=1))

    # 3. Spectral Contrast (7 features) — peak vs valley energy per band
    sc = librosa.feature.spectral_contrast(y=y, sr=sr)
    feats.extend(np.mean(sc, axis=1))

    # 4-8. Single-value features
    feats.append(float(np.mean(librosa.feature.zero_crossing_rate(y))))
    feats.append(float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))))
    feats.append(float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))))
    feats.append(float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))))
    feats.append(float(np.mean(librosa.feature.rms(y=y))))

    return np.array(feats)

def extract_features(file_path):
    """Loads audio file -> returns (50 features, waveform, sample_rate)."""
    try:
        y, sr = librosa.load(file_path, sr=22050, duration=5)
        if len(y) < sr:
            y = np.pad(y, (0, sr - len(y)))
        return extract_features_from_signal(y, sr), y, sr
    except Exception as e:
        print(f"  [ERROR] {file_path}: {e}")
        return None, None, None

# =============================================================
# STEP 4: DATA AUGMENTATION
# =============================================================
def augment_audio(y, sr):
    """Returns list of (augmented_signal, sr) to multiply training data."""
    augmented = []
    # White noise
    augmented.append((y + np.random.randn(len(y)) * 0.005, sr))
    # Pitch shift up / down
    try:
        augmented.append((librosa.effects.pitch_shift(y=y, sr=sr, n_steps=2), sr))
        augmented.append((librosa.effects.pitch_shift(y=y, sr=sr, n_steps=-2), sr))
    except: pass
    # Time stretch
    try:
        augmented.append((librosa.effects.time_stretch(y=y, rate=1.2), sr))
    except: pass
    return augmented

# =============================================================
# DATASET LOADING
# =============================================================
def load_data(dataset_path="dataset", augment=True):
    features_list, labels_list = [], []

    if not os.path.exists(dataset_path):
        os.makedirs(os.path.join(dataset_path, "real"), exist_ok=True)
        os.makedirs(os.path.join(dataset_path, "fake"), exist_ok=True)

    for label_name, label_val in [("real", 0), ("fake", 1)]:
        folder = os.path.join(dataset_path, label_name)
        if not os.path.exists(folder):
            continue
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))]
        if not files:
            continue
        print(f"  Loading {len(files)} files from '{label_name}/' ...")
        for fname in files:
            feat, y, sr = extract_features(os.path.join(folder, fname))
            if feat is not None:
                features_list.append(feat)
                labels_list.append(label_val)
                if augment and y is not None:
                    for ay, asr in augment_audio(y, sr):
                        af = extract_features_from_signal(ay, asr)
                        if af is not None:
                            features_list.append(af)
                            labels_list.append(label_val)

    if len(features_list) == 0:
        print("\n  [WARNING] No audio files found. Using smart dummy data.\n")
        return generate_smart_dummy_data()

    print(f"  Total samples (with augmentation): {len(features_list)}")
    return np.array(features_list), np.array(labels_list)

def generate_smart_dummy_data(n=400):
    """Creates dummy data WITH class separation so the demo model learns patterns."""
    np.random.seed(42)
    half = n // 2
    real = np.random.randn(half, 50) * 0.8
    fake = np.random.randn(half, 50) * 0.8

    # MFCC means differ
    real[:, 0] += 3.5;  fake[:, 0] += 1.0
    real[:, 1] += 1.5;  fake[:, 1] -= 0.5
    # MFCC stds: real varies more
    real[:, 13:26] += 1.2; fake[:, 13:26] += 0.3
    # Spectral Contrast: real is richer
    real[:, 38:45] += 2.0; fake[:, 38:45] += 0.5
    # ZCR
    real[:, 45] += 0.08;  fake[:, 45] += 0.03
    # Spectral Centroid / BW / Rolloff
    real[:, 46] += 2500; fake[:, 46] += 1800
    real[:, 47] += 2200; fake[:, 47] += 1500
    real[:, 48] += 4500; fake[:, 48] += 3200
    # RMS
    real[:, 49] += 0.05; fake[:, 49] += 0.08

    X = np.vstack([real, fake])
    y = np.array([0]*half + [1]*half)
    idx = np.random.permutation(n)
    return X[idx], y[idx]

# =============================================================
# STEP 3 & 5: TRAIN, COMPARE, THRESHOLD TUNING
# =============================================================
def train_models(X_train, y_train):
    models = {}

    print("  Training Random Forest ...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf

    if HAS_XGB:
        print("  Training XGBoost ...")
        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                            eval_metric='logloss', random_state=42)
        xgb.fit(X_train, y_train)
        models['XGBoost'] = xgb
    else:
        print("  Training GradientBoosting ...")
        gb = GradientBoostingClassifier(n_estimators=200, max_depth=6, random_state=42)
        gb.fit(X_train, y_train)
        models['GradientBoosting'] = gb

    print("  Training MLP Neural Network ...")
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500,
                        early_stopping=True, random_state=42)
    mlp.fit(X_train, y_train)
    models['MLP Neural Net'] = mlp

    return models

def evaluate_models(models, X_test, y_test):
    print("\n" + "="*60)
    print("  MODEL COMPARISON RESULTS")
    print("="*60)
    best_name, best_acc, best_model = None, 0, None
    for name, mdl in models.items():
        y_pred = mdl.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc*100:.2f}%")
        print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))
        if acc > best_acc:
            best_acc, best_name, best_model = acc, name, mdl

    print("="*60)
    print(f"  BEST MODEL: {best_name} ({best_acc*100:.2f}%)")
    print("="*60)
    return best_name, best_model

# =============================================================
# STEP 6: SHAP EXPLANATION
# =============================================================
def explain_best_model(model, X_test, feature_names):
    print("\n  Generating SHAP explanation (this may take a moment) ...")
    try:
        explainer = shap.TreeExplainer(model)
    except:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X_test, 50))

    shap_values = explainer.shap_values(X_test[:50])

    if isinstance(shap_values, list) and len(shap_values) == 2:
        sv = shap_values[1]
    elif len(np.shape(shap_values)) == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_test[:50], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=150)
    plt.close()
    print("  Saved -> shap_summary.png")

# =============================================================
# MAIN
# =============================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DEEPFAKE AUDIO DETECTION — TRAINING PIPELINE")
    print("="*60)

    # 1. Load data
    print("\n[1/5] Loading dataset ...")
    X, y = load_data("dataset", augment=True)
    feature_names = get_feature_names()

    # 2. Scale + split
    print("\n[2/5] Scaling features & splitting data (80/20) ...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    # 3. Train models
    print("\n[3/5] Training models ...")
    models = train_models(X_train, y_train)

    # 4. Evaluate & pick best
    print("\n[4/5] Evaluating models ...")
    best_name, best_model = evaluate_models(models, X_test, y_test)

    # 5. Save best model + scaler for the web app
    artifact = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_name': best_name,
        'X_train': X_train
    }
    joblib.dump(artifact, 'model_v2.pkl')
    print(f"\n[5/5] Saved best model to 'model_v2.pkl'")

    # 6. SHAP
    explain_best_model(best_model, X_test, feature_names)

    print("\n  DONE! Now run:  streamlit run app.py")
