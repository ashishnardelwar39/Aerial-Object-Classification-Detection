#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""Streamlit app:  streamlit run app.py"""
import os
import numpy as np, streamlit as st
from PIL import Image

st.set_page_config(page_title="Bird vs Drone", page_icon="🛰️")
st.title("🛰️ Aerial Object Classifier: Bird or Drone")
CLASS_NAMES = ["bird", "drone"]
YOLO_WEIGHTS = "runs/bird_drone/weights/best.pt"

@st.cache_resource
def load_classifier():

    model_path = "models/drone_classifier.keras"

    if not os.path.exists(model_path):
        st.error("Model file not found!")
        st.stop()

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model

@st.cache_resource
def load_yolo():
    from ultralytics import YOLO
    return YOLO(YOLO_WEIGHTS)

file = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    arr = np.expand_dims(np.asarray(img.resize((224, 224)), dtype="float32"), 0)   # raw 0-255; model rescales
    p_drone = float(load_classifier().predict(arr, verbose=0)[0][0])
    label = CLASS_NAMES[int(p_drone >= 0.5)]
    conf = p_drone if label == "drone" else 1 - p_drone
    st.subheader(f"Prediction: {label.upper()}")
    st.progress(conf, text=f"Confidence: {conf:.1%}")
    if conf < 0.7:
        st.warning("Low confidence - treat this result with caution.")

    if os.path.exists(YOLO_WEIGHTS) and st.checkbox("Show YOLOv8 detection (bounding boxes)"):
        res = load_yolo().predict(np.asarray(img), conf=0.25, verbose=False)[0]
        st.image(res.plot()[:, :, ::-1], caption=f"{len(res.boxes)} object(s) detected", use_container_width=True)

