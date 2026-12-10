"""
Streamlit application (Section 4, step 11).
Run: streamlit run app.py
"""

import streamlit as st
from PIL import Image

import config
from inference import WasteClassifier

st.set_page_config(page_title="Smart Waste Classification", page_icon="♻️", layout="centered")

st.title("♻️ AI-Powered Smart Waste Classification")
st.caption("Ensemble of MobileNetV3, EfficientNetB0 and ResNet50V2 with multi-scale "
           "feature fusion, OOD detection, confidence filtering, and decision fusion.")


@st.cache_resource
def load_classifier():
    return WasteClassifier()


try:
    clf = load_classifier()
except Exception as e:
    st.error(f"Could not load trained models. Run train.py and hpo_ensemble_weights.py "
             f"first.\n\nDetails: {e}")
    st.stop()

uploaded = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input image", use_container_width=True)

    with st.spinner("Running ensemble inference..."):
        result = clf.predict(image)

    st.subheader("Result")

    if result.status == "unknown":
        st.error(f"⚠️ Unknown waste — this doesn't look like any of the six trained "
                 f"categories (confidence {result.confidence:.2f} < {config.OOD_THRESHOLD}).")
    elif result.status == "uncertain":
        st.warning(f"🤔 Uncertain — the model isn't confident enough to commit to a label "
                   f"(confidence {result.confidence:.2f} < {config.CONFIDENCE_THRESHOLD}).")
    else:
        label = result.label.replace("_", " ").title()
        st.success(f"**{label}**  (confidence {result.confidence:.2%})")
        st.info(f"Disposal tip: {config.DISPOSAL_RECOMMENDATIONS[result.label]}")

        grade_color = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}[result.reliability_grade]
        st.markdown(f"**Reliability:** {grade_color} {result.reliability_grade}  "
                    f"(Agreement {result.agreement:.2f} · Gap {result.ambiguity_gap:.2f} "
                    f"· Score {result.reliability_score:.2f})")

    st.subheader("Per-model breakdown")
    for name, label in result.per_backbone_labels.items():
        st.write(f"- **{name}** predicts: {label.replace('_', ' ').title()}")

    st.subheader("Ensemble probability distribution")
    probs_dict = {cls: p for cls, p in zip(config.CLASS_NAMES, result.ensemble_probs)}
    st.bar_chart(probs_dict)
else:
    st.info("Upload an image to classify it.")
