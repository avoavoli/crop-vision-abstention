"""Streamlit demo:  streamlit run app.py   (or  python main.py app)

Upload a leaf photo -> the system either names the crop condition (with a
calibrated confidence) or ABSTAINS when the image looks unfamiliar.
"""
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

import config as C
from inference import Predictor, pretty

st.set_page_config(page_title="Crop Condition - Trust-Aware Classifier", page_icon="🌿", layout="wide")

SAMPLES = C.ROOT / "04_Dataset" / "Sample_Data"
MODELS = {"strong": "Proposed (strong augmentation)", "baseline": "Baseline (light augmentation)"}


@st.cache_resource
def get_predictor(name):
    return Predictor(name)


st.markdown("""
<style>
.card{padding:1.1rem 1.4rem;border-radius:14px;margin:.4rem 0 1rem 0;color:#fff}
.ok{background:#1B5E20}.no{background:#B26A00}
.card h2{margin:0;color:#fff}.card p{margin:.3rem 0 0 0;opacity:.92}
</style>""", unsafe_allow_html=True)

st.title("🌿 Crop Condition Classifier that knows when it doesn't know")
st.caption("EfficientNet-B0 + temperature-scaled confidence + energy / Mahalanobis abstention  |  "
           "Advanced Algorithms - Experiential Learning")

with st.sidebar:
    st.header("Settings")
    mname = st.selectbox("Model", list(MODELS), format_func=MODELS.get)
    keep = st.slider("Strictness: familiar images that must be accepted", 0.80, 0.99, 0.95, 0.01,
                     help="Higher = answers more often but accepts more risk. "
                          "Lower = abstains more often (safer).")
    st.markdown("**How to read the result**\n\n- Green card: prediction given.\n"
                "- Orange card: the system *abstains* because the image looks unfamiliar.")

predictor = get_predictor(mname)
predictor.set_strictness(keep)

sample_files = sorted(p.name for p in SAMPLES.glob("*.jpg")) if SAMPLES.exists() else []
qp = st.query_params.get("sample")
left, right = st.columns([1, 1.15], gap="large")
image, source = None, ""
with left:
    up = st.file_uploader("Upload a leaf photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if sample_files:
        idx = sample_files.index(qp) + 1 if qp in sample_files else 0
        pick = st.selectbox("...or try a sample image", ["-"] + sample_files, index=idx)
    else:
        pick = "-"
    if up is not None:
        try:
            image = Image.open(up)
            image.load()
            source = up.name
        except (UnidentifiedImageError, OSError):
            st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
    elif pick != "-":
        image, source = Image.open(SAMPLES / pick), pick
    if image is not None:
        if min(image.size) < 64:
            st.warning("Image is very small (< 64 px); the result may be unreliable.")
        st.image(image, caption=source, use_container_width=True)

with right:
    if image is None:
        st.info("Upload a photo or choose a sample on the left to start.")
    else:
        d = predictor.predict(image)
        if d.accepted:
            st.markdown(f'<div class="card ok"><h2>✅ {pretty(d.predicted)}</h2>'
                        f'<p>Calibrated confidence: <b>{d.confidence:.1%}</b></p></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="card no"><h2>⚠️ Abstained - image looks unfamiliar</h2>'
                        '<p>No prediction is given. Ask an expert or retake the photo.</p></div>',
                        unsafe_allow_html=True)
        st.write(d.reason)
        st.subheader("Why?")
        c1, c2, c3 = st.columns(3)
        c1.metric("Fused familiarity score", f"{d.fused_score:.2f}", f"threshold {d.threshold:.2f}",
                  delta_color="off")
        c2.metric("Energy score", f"{d.energy:.1f}")
        c3.metric("Mahalanobis score", f"{d.mahalanobis:.0f}")
        st.progress(float(min(max((d.fused_score - (d.threshold - 6)) / 12, 0), 1)),
                    text="familiarity gauge (right of the middle = familiar)")
        st.subheader("Top-3 candidate classes (for reference)")
        for c, p in d.top3:
            st.progress(float(p), text=f"{pretty(c)} - {p:.1%}")
        if not d.accepted:
            st.caption("The candidates above are shown only for transparency; the system does not trust them.")
