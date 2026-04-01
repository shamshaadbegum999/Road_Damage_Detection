import streamlit as st
from ultralytics import YOLO
from PIL import Image

# Load YOLO model
model = YOLO("best.pt")

st.title("🚧 Road Damage Detection")

uploaded_file = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    results = model(image)

    if results[0].boxes is not None:
        count = len(results[0].boxes)
    else:
        count = 0

    st.write(f"Objects Detected: {count}")

    result_image = results[0].plot()

    st.image(result_image, caption="Detection Result", use_container_width=True)