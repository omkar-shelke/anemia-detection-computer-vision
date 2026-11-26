
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Anaemia Detection",
    page_icon="👁️",
    layout="centered"
)

# Model path
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "models",
    "anemia_mobilenetv2.keras"
)

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# Application heading
st.title("👁️ Anaemia Detection")
st.write("Experimental eye-image classification using MobileNetV2")

st.info(
    "Educational demonstration only. This model is not "
    "clinically validated and cannot diagnose anaemia."
)

# Upload image
uploaded_file = st.file_uploader(
    "Upload an eye/conjunctiva image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    if st.button("Classify Image"):

        try:
            model = load_model()

            # Resize image
            image = image.resize((224, 224))

            # Convert to array
            img_array = np.array(image, dtype=np.float32)

            # Normalize to 0-1
            img_array = img_array / 255.0

            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            prediction = model.predict(img_array, verbose=0)

            predicted_class = int(np.argmax(prediction, axis=1)[0])
            confidence = float(np.max(prediction))

            if predicted_class == 1:
                st.subheader("Model output: Anaemia class")
            else:
                st.subheader("Model output: Normal class")

            st.write(
                f"Model confidence score: {confidence * 100:.2f}%"
            )

            st.caption(
                "This score is not a medical probability or diagnosis."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
