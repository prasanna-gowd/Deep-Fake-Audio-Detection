"""
=============================================================
Deepfake Audio Detector — Premium UI (v2.1)
=============================================================
"""
import streamlit as st
import streamlit.components.v1 as components
import os, tempfile, warnings
import numpy as np
import librosa, librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import shap
import lime, lime.lime_tabular
warnings.filterwarnings('ignore')

st.set_page_config(page_title="DeepSonic AI", page_icon="🔊", layout="wide")

# =============================================================
# PREMIUM CSS
# =============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* Global */
html, body, [class*="st-"] { font-family: 'Space Grotesk', sans-serif !important; }
.block-container { padding-top: 2rem !important; max-width: 1100px; }

/* Hero */
.hero-badge {
    display: inline-block;
    background: rgba(124,77,255,0.15);
    color: #B388FF;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-bottom: 10px;
}
.hero-title {
    font-size: 48px;
    font-weight: 700;
    background: linear-gradient(135deg, #7C4DFF 0%, #448AFF 50%, #18FFFF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
    margin-bottom: 8px;
}
.hero-sub {
    font-size: 17px;
    color: #8B949E;
    margin-bottom: 32px;
}

/* Glass Cards */
.glass-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 24px;
    backdrop-filter: blur(12px);
    margin-bottom: 16px;
}
.glass-card h4 {
    color: #E6EDF3;
    margin-top: 0;
    margin-bottom: 12px;
    font-weight: 600;
}

/* Result Cards */
.result-real {
    background: linear-gradient(135deg, rgba(0,230,118,0.12), rgba(0,230,118,0.04));
    border: 1px solid rgba(0,230,118,0.25);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.result-real .icon { font-size: 48px; margin-bottom: 8px; }
.result-real .label { font-size: 28px; font-weight: 700; color: #00E676; }
.result-real .desc  { font-size: 14px; color: #69F0AE; margin-top: 4px; }

.result-fake {
    background: linear-gradient(135deg, rgba(255,82,82,0.12), rgba(255,82,82,0.04));
    border: 1px solid rgba(255,82,82,0.25);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.result-fake .icon { font-size: 48px; margin-bottom: 8px; }
.result-fake .label { font-size: 28px; font-weight: 700; color: #FF5252; }
.result-fake .desc  { font-size: 14px; color: #FF8A80; margin-top: 4px; }

/* Confidence Meter */
.conf-box {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
}
.conf-value {
    font-size: 52px;
    font-weight: 700;
    background: linear-gradient(135deg, #7C4DFF, #448AFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
}
.conf-label {
    color: #8B949E;
    font-size: 14px;
    margin-top: 6px;
}
.conf-bar {
    width: 100%;
    height: 8px;
    background: rgba(255,255,255,0.06);
    border-radius: 4px;
    margin-top: 16px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.8s ease;
}

/* Section headers */
.section-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 16px 0;
}
.section-head .dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    background: #7C4DFF;
}
.section-head span {
    font-size: 20px;
    font-weight: 600;
    color: #E6EDF3;
}

/* Stat pills */
.stat-row { display: flex; gap: 12px; margin-top: 12px; flex-wrap: wrap; }
.stat-pill {
    background: rgba(124,77,255,0.08);
    border: 1px solid rgba(124,77,255,0.18);
    border-radius: 10px;
    padding: 12px 18px;
    text-align: center;
    flex: 1;
    min-width: 120px;
}
.stat-pill .val { font-size: 22px; font-weight: 700; color: #B388FF; }
.stat-pill .lbl { font-size: 12px; color: #8B949E; margin-top: 2px; }

/* Footer */
.app-footer {
    text-align: center;
    margin-top: 48px;
    padding: 20px 0;
    border-top: 1px solid rgba(255,255,255,0.06);
    color: #484F58;
    font-size: 13px;
}
.app-footer a { color: #7C4DFF; text-decoration: none; }
</style>
""", unsafe_allow_html=True)

# =============================================================
# Backend Functions (same logic, unchanged)
# =============================================================
def get_feature_names():
    names = []
    for i in range(1,14): names.append(f"MFCC_{i}_mean")
    for i in range(1,14): names.append(f"MFCC_{i}_std")
    for i in range(1,13): names.append(f"Chroma_{i}")
    for i in range(1,8):  names.append(f"SpectContrast_{i}")
    names += ["ZCR","SpectCentroid","SpectBandwidth","SpectRolloff","RMS_Energy"]
    return names

def extract_features_from_signal(y, sr):
    f = []
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    f.extend(np.mean(mfccs, axis=1)); f.extend(np.std(mfccs, axis=1))
    f.extend(np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1))
    f.extend(np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1))
    f.append(float(np.mean(librosa.feature.zero_crossing_rate(y))))
    f.append(float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))))
    f.append(float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))))
    f.append(float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))))
    f.append(float(np.mean(librosa.feature.rms(y=y))))
    return np.array(f)

def extract_features(fp):
    y, sr = librosa.load(fp, sr=22050, duration=5)
    if len(y) < sr: y = np.pad(y, (0, sr - len(y)))
    return extract_features_from_signal(y, sr), y, sr

@st.cache_resource
def load_model():
    if os.path.exists("model_v2.pkl"):
        a = joblib.load("model_v2.pkl")
        return a['model'], a['scaler'], a.get('X_train'), a.get('model_name','Model'), False
    np.random.seed(42); h=200
    r=np.random.randn(h,50)*0.8; f=np.random.randn(h,50)*0.8
    r[:,0]+=3.5; f[:,0]+=1.0; r[:,13:26]+=1.2; f[:,13:26]+=0.3
    r[:,38:45]+=2.0; f[:,38:45]+=0.5; r[:,45]+=0.08; f[:,45]+=0.03
    r[:,46]+=2500; f[:,46]+=1800; r[:,49]+=0.05; f[:,49]+=0.08
    X=np.vstack([r,f]); y=np.array([0]*h+[1]*h)
    sc=StandardScaler(); X=sc.fit_transform(X)
    m=RandomForestClassifier(n_estimators=200,max_depth=15,random_state=42); m.fit(X,y)
    return m, sc, X, 'Demo Model', True

# Plot helpers with dark theme
plt.rcParams.update({
    'figure.facecolor': '#0E1117', 'axes.facecolor': '#161B22',
    'axes.edgecolor': '#30363D', 'axes.labelcolor': '#8B949E',
    'text.color': '#E6EDF3', 'xtick.color': '#8B949E', 'ytick.color': '#8B949E',
    'grid.color': '#21262D',
})

def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    librosa.display.waveshow(y, sr=sr, ax=ax, alpha=0.7, color="#7C4DFF")
    ax.set_title("Waveform", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); return fig

def plot_mel(y, sr):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
    librosa.display.specshow(S, sr=sr, x_axis='time', y_axis='mel', ax=ax, cmap='inferno')
    ax.set_title("Mel Spectrogram", fontsize=12, fontweight='bold', pad=10)
    fig.tight_layout(); return fig

def plot_shap(model, feat, fnames):
    try: ex = shap.TreeExplainer(model)
    except: ex = shap.KernelExplainer(model.predict_proba, shap.sample(feat.reshape(1,-1),10))
    sv = ex.shap_values(feat.reshape(1,-1))
    if isinstance(sv,list): v=sv[1][0]
    elif len(np.shape(sv))==3: v=sv[0,:,1]
    else: v=sv[0]
    idx = np.argsort(np.abs(v))[-15:]  # top 15 features
    fig, ax = plt.subplots(figsize=(7,5))
    colors = ['#FF5252' if v[i]>0 else '#448AFF' for i in idx]
    ax.barh([fnames[i] for i in idx], v[idx], color=colors, height=0.6)
    ax.set_title("SHAP — Top Feature Impacts", fontsize=12, fontweight='bold', pad=10)
    ax.axvline(0, color='#30363D', linewidth=0.8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); return fig

def get_lime_html(model, Xbg, feat, fnames):
    if Xbg is None: Xbg = np.random.randn(100,50)
    e = lime.lime_tabular.LimeTabularExplainer(Xbg, feature_names=fnames,
        class_names=["Real","Fake"], mode="classification", random_state=42)
    return e.explain_instance(feat, model.predict_proba).as_html()

# =============================================================
# SIDEBAR
# =============================================================
with st.sidebar:
    st.markdown("### 🔊 DeepSonic AI")
    st.caption("Intelligent Audio Forensics")
    st.markdown("---")
    st.markdown("##### ⚙️ Settings")
    threshold = st.slider("Detection Threshold", 0.30, 0.90, 0.50, 0.05,
                          help="Lower = catches more fakes. Higher = fewer false alarms.")
    st.markdown("---")
    st.markdown("##### 📖 Quick Guide")
    st.markdown("""
    1. Upload a `.wav` audio file
    2. Listen to the playback
    3. Press **Analyze**
    4. Review AI verdict + explanations
    """)
    st.markdown("---")
    st.markdown("##### 📎 Supported")
    st.code(".wav files (up to 200 MB)", language=None)

# =============================================================
# MAIN
# =============================================================
# Hero
st.markdown('<div class="hero-badge">🔬 AI-POWERED AUDIO FORENSICS</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">DeepSonic AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Detect AI-generated fake voices with explainable machine learning — powered by SHAP & LIME</div>', unsafe_allow_html=True)

model, scaler, X_bg, model_name, is_demo = load_model()
if is_demo:
    st.warning("🧪 **Demo mode** — no trained model found. Run `python deepfake_detection.py` to train on real data.")

# Upload
st.markdown("""<div class="section-head"><div class="dot"></div><span>Upload Audio</span></div>""", unsafe_allow_html=True)
uploaded = st.file_uploader("Drop a .wav voice recording", type=["wav"], label_visibility="collapsed")

if uploaded:
    st.markdown(f"""
    <div class="glass-card">
        <h4>🎵 {uploaded.name}</h4>
        <span style="color:#8B949E;font-size:13px;">Size: {uploaded.size/1024:.1f} KB · Format: WAV</span>
    </div>
    """, unsafe_allow_html=True)
    st.audio(uploaded, format='audio/wav')

    c1, c2, c3 = st.columns([1.2, 2, 1.2])
    with c2:
        go = st.button("⚡  Analyze Audio", use_container_width=True, type="primary")

    if go:
        with st.spinner("🔍 Extracting 50 features & running AI inference..."):
            tmp = os.path.join(tempfile.gettempdir(), "ds_upload.wav")
            with open(tmp,"wb") as f: f.write(uploaded.getbuffer())
            raw, y, sr = extract_features(tmp)
            os.remove(tmp)

            if raw is None:
                st.error("❌ Could not process this audio file.")
            else:
                feat = scaler.transform(raw.reshape(1,-1))[0]
                prob = model.predict_proba(feat.reshape(1,-1))[0]
                fake_p = prob[1]; pred = 1 if fake_p >= threshold else 0
                conf = (fake_p if pred==1 else prob[0]) * 100
                fnames = get_feature_names()
                duration = len(y) / sr

                # ---- RESULT ----
                st.markdown("""<div class="section-head"><div class="dot"></div><span>Analysis Result</span></div>""", unsafe_allow_html=True)

                r1, r2 = st.columns([1.5, 1])
                with r1:
                    if pred == 1:
                        st.markdown("""<div class="result-fake">
                            <div class="icon">🚨</div>
                            <div class="label">FAKE AUDIO DETECTED</div>
                            <div class="desc">This voice appears to be AI-generated</div>
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown("""<div class="result-real">
                            <div class="icon">✅</div>
                            <div class="label">AUTHENTIC AUDIO</div>
                            <div class="desc">This voice appears to be a real human</div>
                        </div>""", unsafe_allow_html=True)

                with r2:
                    bar_color = "#FF5252" if pred==1 else "#00E676"
                    st.markdown(f"""<div class="conf-box">
                        <div class="conf-value">{conf:.1f}%</div>
                        <div class="conf-label">Confidence Score</div>
                        <div class="conf-bar"><div class="conf-fill" style="width:{conf}%;background:{bar_color};"></div></div>
                    </div>""", unsafe_allow_html=True)

                # Stats
                st.markdown(f"""<div class="stat-row">
                    <div class="stat-pill"><div class="val">{duration:.1f}s</div><div class="lbl">Duration</div></div>
                    <div class="stat-pill"><div class="val">{sr}</div><div class="lbl">Sample Rate</div></div>
                    <div class="stat-pill"><div class="val">50</div><div class="lbl">Features</div></div>
                    <div class="stat-pill"><div class="val">{model_name}</div><div class="lbl">Model</div></div>
                </div>""", unsafe_allow_html=True)

                # ---- VISUALIZATIONS ----
                st.markdown("""<div class="section-head"><div class="dot"></div><span>Audio Visualizations</span></div>""", unsafe_allow_html=True)
                v1, v2 = st.columns(2)
                with v1: st.pyplot(plot_waveform(y, sr))
                with v2: st.pyplot(plot_mel(y, sr))

                # ---- XAI ----
                st.markdown("""<div class="section-head"><div class="dot"></div><span>Explainability — Why This Decision?</span></div>""", unsafe_allow_html=True)
                x1, x2 = st.columns(2)
                with x1:
                    st.markdown("**SHAP Feature Impact**")
                    st.caption("Red bars push toward FAKE. Blue bars push toward REAL.")
                    st.pyplot(plot_shap(model, feat, fnames))
                with x2:
                    st.markdown("**LIME Decision Rules**")
                    st.caption("Human-readable conditions the model used for this audio.")
                    components.html(get_lime_html(model, X_bg, feat, fnames), height=480, scrolling=True)

# Footer
st.markdown("""<div class="app-footer">
    Built with ❤️ using Machine Learning & Explainable AI · 
    <a href="#">DeepSonic AI</a> v2.1
</div>""", unsafe_allow_html=True)
