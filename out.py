import streamlit as st
from final import predict, get_audio
from PIL import Image
import numpy as np
import cv2

st.title("Word Reader")

st.header("Upload Photo")

image = st.file_uploader("Upload Image to Decipher:", type=["jpg", "jpeg", "png"])

if image is not None:
    image = Image.open(image)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    image = np.array(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

st.header("Results")

if st.button("What does it say?", type="primary"):
    if image is None:
        st.warning("Please upload an image!")
    
    result = predict(image)
    st.success(f"Results: {result}")
    
    get_audio(result)
    st.audio("./audio.mp3")