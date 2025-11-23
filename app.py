import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras import backend as K
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import time

# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------
st.set_page_config(
    page_title="Chest X-Ray Pneumonia Classifier",
    layout="wide",
    page_icon="🩺"
)

# ----------------------------------------------------
# CUSTOM CSS
# ----------------------------------------------------
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.upload-area {
    padding: 25px;
    border-radius: 12px;
    border: 3px dashed #1f77b4;
    background-color: #eef6ff;
    text-align: center;
    font-size: 18px;
    color: #1f77b4;
    font-weight: 600;
}

.pred-card {
    padding: 18px;
    border-radius: 12px;
    font-size: 24px;
    font-weight: bold;
    text-align: center;
}

.normal {
    background-color: #d4efdf;
    border: 2px solid #1e8449;
    color: #1e8449;
}

.pneumonia {
    background-color: #fadbd8;
    border: 2px solid #c0392b;
    color: #c0392b;
}

.footer {
    margin-top: 40px;
    text-align: center;
    color: #777;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------
@st.cache_resource
def load_cxr_model():
    return load_model("chest_resnet50.h5")

model = load_cxr_model()
class_names = ["NORMAL", "PNEUMONIA"]

# ----------------------------------------------------
# HEADER
# ----------------------------------------------------
st.title("🩺 Chest X-Ray Pneumonia Classifier")
st.write("AI-powered medical imaging diagnosis — Upload an X-ray to get predictions, confidence levels, and Grad-CAM visualization.")

# ----------------------------------------------------
# SINGLE DEFAULT FILE UPLOADER
# ----------------------------------------------------
uploaded_file = st.file_uploader("📁 Upload a Chest X-Ray Image", type=["jpg", "jpeg", "png"])

# ----------------------------------------------------
# GRAD-CAM FUNCTION (FIXED)
# ----------------------------------------------------
def generate_gradcam(img_array, model, last_conv_layer="conv5_block3_out"):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        loss = predictions[:, tf.argmax(predictions[0])]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_output), axis=-1)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    return heatmap  # Removed .numpy()

# ----------------------------------------------------
# WHEN IMAGE IS UPLOADED
# ----------------------------------------------------
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(img, caption="Uploaded X-Ray Image", use_column_width=True)

    # Preprocess
    img_resized = img.resize((224, 224))
    x = image.img_to_array(img_resized)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    with st.spinner("🔍 Analyzing X-Ray Image..."):
        time.sleep(1)
        pred = model.predict(x)

    class_idx = np.argmax(pred)
    confidence = pred[0][class_idx] * 100
    label = class_names[class_idx]

    # Prediction Card
    card_class = "normal" if label == "NORMAL" else "pneumonia"

    with col2:
        st.markdown(
            f'<div class="pred-card {card_class}">Prediction: {label}</div>',
            unsafe_allow_html=True
        )
        st.write(f"### Confidence: **{confidence:.2f}%**")
        st.progress(float(confidence) / 100)

    # ----------------------------------------------------
    # INTERACTIVE TABS
    # ----------------------------------------------------
    tab1, tab2, tab3 = st.tabs(["📊 Probability Chart", "🔥 Grad-CAM", "ℹ Model Info"])

    # TAB 1 — Probability Chart
    with tab1:
        st.subheader("Class Probability Distribution")

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(class_names, pred[0], color=["#1e8449", "#c0392b"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        st.pyplot(fig)

    # TAB 2 — Grad-CAM Visualization
    with tab2:
        st.subheader("Grad-CAM Heatmap")

        heatmap = generate_gradcam(x, model)
        heatmap = cv2.resize(heatmap, (img.size[0], img.size[1]))
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)

        superimposed = cv2.addWeighted(np.array(img), 0.6, heatmap, 0.4, 0)

        st.image(superimposed, caption="Grad-CAM Heatmap", use_column_width=True)

    # TAB 3 — Model Info
    with tab3:
        st.subheader("Model Summary")
        with st.expander("Show Model Architecture Summary"):
            summary_str = []
            model.summary(print_fn=lambda x: summary_str.append(x))
            st.text("\n".join(summary_str))

# ----------------------------------------------------
# FOOTER
# ----------------------------------------------------
st.markdown('<div class="footer">Built with ❤️ using Streamlit & TensorFlow</div>', unsafe_allow_html=True)
