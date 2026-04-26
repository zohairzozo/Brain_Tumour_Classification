import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# -------------------------------
# Load TFLite model
# -------------------------------
@st.cache_resource  # cache so it's loaded only once
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="model.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite_model()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# -------------------------------
# Prediction function
# -------------------------------
def predict_tflite(image: Image.Image, target_size=(128, 128)):
    # Resize & preprocess
    img = image.resize(target_size)
    img_array = np.array(img).astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], img_array)

    # Run inference
    interpreter.invoke()

    # Get prediction
    prediction = interpreter.get_tensor(output_details[0]['index'])
    prediction_value = prediction[0][0]

    if prediction_value > 0.5:
        return f"✅ Healthy ({prediction_value * 100:.2f}%)"
    else:
        return f"⚠️ Tumor ({(1 - prediction_value) * 100:.2f}%)"

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🧠 Brain Tumor Detection (TFLite Model)")
st.write("Upload an MRI scan to check if it shows **Healthy** or **Tumor**.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Make prediction
    result = predict_tflite(img)
    st.subheader("Prediction Result")
    st.success(result)
