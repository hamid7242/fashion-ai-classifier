import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model(
    "../models/fashion_model.keras"
)

classes = [
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot'
]

st.title("Fashion AI Classifier")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image,width=200)

    image = image.convert("L")

    image = image.resize((28,28))

    image = np.array(image)/255.0

    image = image.reshape(1,28,28)

    prediction = model.predict(image)

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction)*100

    st.success(
        f"Prediction: {classes[predicted_class]}"
    )

    st.write(
        f"Confidence: {confidence:.2f}%"
    )