# nndl_Pneumonia_detection
# 🩺 Pneumonia Detection from Chest X-Rays

A deep learning–based web application that detects **Pneumonia** from chest X-ray images.  
Users can upload an X-ray image, and the trained model (MobileNet) will analyze it and return the prediction with confidence score.

---

## 🚀 Features
- 📤 **Upload X-Ray Images** – drag & drop or select from your computer  
- 👀 **Instant Preview** before sending to the backend  
- 🤖 **Deep Learning Model (MobileNet)** trained on normal vs pneumonia X-rays  
- 📊 **Prediction Result with Confidence %**  
- 🎨 Modern, responsive frontend (HTML, CSS, JavaScript)  
- 🔗 **Flask Backend API** with CORS enabled  

---

## 📂 Project Structure
nndl_project/
│
├── frontend/
│ ├── index.html # Main frontend UI
│ ├── style.css # Styling
│ └── script.js # Upload + prediction logic
│
├── pneumonia_mobilenet_model.h5 # Trained model (place here)
├── app.py # Flask backend
├── requirements.txt # Dependencies
└── README.md # Project documentation


---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/yourusername/pneumonia-detection.git
cd pneumonia-detection

2️⃣ Create a Virtual Environment (Python 3.11 recommended)
py -3.11 -m venv venv
source venv/Scripts/activate    # Git Bash / Linux / Mac
venv\Scripts\activate           # Windows CMD

3️⃣ Install Dependencies
pip install --upgrade pip
pip install -r requirements.txt

4️⃣ Run Flask Server
python app.py


Flask will start on:

http://localhost:5000

5️⃣ Run the Frontend

Open frontend/index.html in Live Server (VS Code extension)

Upload an X-ray → get predictions from Flask backend

🧠 Model Information

Architecture: MobileNet (transfer learning)

Input size: 150x150x3 (RGB images)

Trained on: Chest X-ray dataset (Normal vs Pneumonia)

Output: Binary classification → NORMAL / PNEUMONIA

🔍 API Endpoints
POST /predict

Accepts an image file via multipart/form-data

Returns JSON:

{
  "result": "PNEUMONIA",
  "confidence": 92.34,
  "image_url": "data:image/jpeg;base64,..."
}

GET /health

Health check for API

{
  "status": "healthy",
  "model_loaded": true
}

⚠️ Disclaimer

This project is intended for educational and research purposes only.
It is not a medical diagnostic tool. Always consult certified healthcare professionals for medical advice.

🛠️ Tech Stack

Frontend: HTML, CSS, JavaScript

Backend: Flask (Python)

Deep Learning: TensorFlow / Keras (MobileNet)

Others: OpenCV, Pillow, NumPy