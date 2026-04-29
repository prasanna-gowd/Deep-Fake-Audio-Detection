# 🔊 DeepSonic AI — Deepfake Audio Detection

> AI-powered fake audio detection with Explainable AI (SHAP & LIME)

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🚀 Overview

DeepSonic AI detects whether a voice recording is **real human speech** or **AI-generated (deepfake)** using machine learning and explainable AI.

### Key Features
- 🎯 **50 audio features** extracted (MFCC, Chroma, Spectral Contrast, ZCR, and more)
- 🤖 **3 models compared** — Random Forest, XGBoost, MLP Neural Network
- 📊 **SHAP & LIME** explainability for transparent AI decisions
- 🎚️ **Adjustable detection threshold** to tune sensitivity
- 🖥️ **Premium dark-themed Streamlit UI** with glassmorphism design

---

## 🖼️ Screenshots

| Upload & Analyze | Results & XAI |
|---|---|
| Upload a `.wav` file and click Analyze | See verdict, confidence, waveform, spectrogram, SHAP & LIME |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.8+ |
| ML Models | Random Forest, XGBoost, MLP |
| Audio Processing | Librosa |
| Explainability | SHAP, LIME |
| Frontend | Streamlit |
| Feature Scaling | StandardScaler (scikit-learn) |

---

## 📂 Project Structure

```
Deep-Fake-Audio-Detection/
├── app.py                    # Streamlit web application (Premium UI)
├── deepfake_detection.py     # Training pipeline (50 features, 3 models)
├── requirements.txt          # Python dependencies
├── .gitignore
├── .streamlit/
│   └── config.toml           # Dark theme configuration
└── dataset/                  # Place audio files here
    ├── real/                 # Real human voice .wav files
    └── fake/                 # AI-generated voice .wav files
```

---

## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/prasanna-gowd/Deep-Fake-Audio-Detection.git
cd Deep-Fake-Audio-Detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Add your audio files
Place `.wav` files in `dataset/real/` and `dataset/fake/`.

### 4. Train the model
```bash
python deepfake_detection.py
```

### 5. Launch the web app
```bash
streamlit run app.py
```

---

## 🔬 How It Works

1. **Feature Extraction** — 50 audio features are extracted using Librosa (MFCCs, Chroma, Spectral Contrast, ZCR, Spectral Centroid/Bandwidth/Rolloff, RMS Energy)
2. **Data Augmentation** — Training data is augmented with noise, pitch shifts, and time stretching
3. **Model Training** — Three models are trained and compared; the best is auto-selected
4. **Prediction** — Upload audio → extract features → scale → predict Real/Fake
5. **Explainability** — SHAP shows global feature importance; LIME explains individual predictions

---

## 📈 Features Extracted (50 total)

| Feature | Count | Purpose |
|---|---|---|
| MFCC (mean + std) | 26 | Vocal tract shape & variability |
| Chroma | 12 | Pitch class distribution |
| Spectral Contrast | 7 | Peak vs valley energy |
| ZCR | 1 | High-frequency content |
| Spectral Centroid | 1 | Audio brightness |
| Spectral Bandwidth | 1 | Frequency range |
| Spectral Rolloff | 1 | Energy drop-off point |
| RMS Energy | 1 | Overall loudness |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

**Prasanna Gowd**
- GitHub: [@prasanna-gowd](https://github.com/prasanna-gowd)
