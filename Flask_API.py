from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Define constants (should match training constants)
IMG_WIDTH = 150
IMG_HEIGHT = 150

# Load the trained model
MODEL_PATH = 'best_model.keras'
model = None
CLASS_NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street'] # Must match training order

def load_my_model():
    global model
    try:
        model = load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

def preprocess_image(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).resize((IMG_WIDTH, IMG_HEIGHT))
        img_array = np.array(img)
        if img_array.shape[-1] == 4: # Handle RGBA images by converting to RGB
            img_array = img_array[..., :3]
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.cast(img_array, tf.float32) / 255.0
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded."}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        image_bytes = file.read()
        processed_image = preprocess_image(image_bytes)
        if processed_image is None:
            return jsonify({"error": "Failed to preprocess image."}), 400

        predictions = model.predict(processed_image)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        predicted_class_name = CLASS_NAMES[predicted_class_index]
        confidence = float(np.max(predictions)) # Convert to standard Python float

        return jsonify({
            "predicted_class": predicted_class_name,
            "confidence": f"{confidence:.4f}"
        })

if __name__ == '__main__':
    load_my_model() # Load model when the app starts
    # In a Colab environment, you might need to expose the port differently
    # For local testing, you can use app.run(debug=True, host='0.0.0.0', port=5000)
    print("Flask app is ready. To run this in Colab, you'll need to use ngrok or similar.")
    print("For testing, you can make a POST request to /predict with an image file.")
