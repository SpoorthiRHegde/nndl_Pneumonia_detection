from flask import Flask, render_template, request, jsonify
from flask_cors import CORS  # Add this import
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__, template_folder='frontend', static_folder='frontend')
CORS(app)  # Enable CORS for all routes

# Load the trained model
try:
    model = load_model('pneumonia_mobilenet_model.h5')
    print("Model loaded successfully!")
except:
    print("Warning: Could not load model. Please train the model first.")
    model = None

# Image dimensions for model input
IMG_HEIGHT = 150
IMG_WIDTH = 150

def preprocess_image(image):
    """Preprocess the image for prediction"""
    # Resize image
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    # Convert to array
    img_array = img_to_array(image)
    # Normalize pixel values
    img_array = img_array / 255.0
    # Expand dimensions to match model input shape
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def index():
    return "Flask API is running! Use Live Server for frontend."

@app.route('/predict', methods=['POST', 'OPTIONS'])  # Add OPTIONS method
def predict():
    if model is None:
        return jsonify({'error': 'Model not available. Please train the model first.'})
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    try:
        # Read and preprocess image
        image = Image.open(file.stream).convert('RGB')
        processed_image = preprocess_image(image)
        
        # Make prediction
        prediction = model.predict(processed_image)
        confidence = float(prediction[0][0])
        
        # Determine result
        if confidence > 0.5:
            result = "PNEUMONIA"
            confidence_percent = confidence * 100
        else:
            result = "NORMAL"
            confidence_percent = (1 - confidence) * 100
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=85)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        response = jsonify({
            'result': result,
            'confidence': round(confidence_percent, 2),
            'image_url': f"data:image/jpeg;base64,{img_str}"
        })
        
        # Add CORS headers
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response
        
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'})

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("🚀 Flask API running on: http://localhost:5000")
    print("📊 Access this from your Live Server frontend")
    app.run(debug=True, host='0.0.0.0', port=5000)