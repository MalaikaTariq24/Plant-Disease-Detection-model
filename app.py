import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# Page config
st.set_page_config(
    page_title="🌿 Plant Disease Detection",
    page_icon="🌱",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 1.2rem;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.4);
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 15px;
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-top: 1rem;
    }
    .disease-name {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 0.5rem;
    }
    .confidence {
        font-size: 1.2rem;
        color: #27ae60;
        font-weight: 600;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #11998e, #38ef7d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .upload-section {
        background: white;
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin-bottom: 2rem;
    }
    .prediction-section {
        background: white;
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="header-title">🌿 Plant Disease Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a leaf image to detect plant diseases using deep learning</p>', unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_cnn_model():
    try:
        model_path = 'plant_disease_model.h5'
        if os.path.exists(model_path):
            model = load_model(model_path)
            return model
        else:
            st.warning("⚠️ Model file not found. Please train the model first or place 'plant_disease_model.h5' in the current directory.")
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_cnn_model()

# Class names
class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# Function to predict
def predict_image(img, model):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    return class_names[predicted_class], confidence

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload Image")
    st.markdown("Upload a clear image of a plant leaf to detect diseases.")
    
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png'],
        help="Supported formats: JPG, JPEG, PNG"
    )
    
    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file)
        st.image(image_pil, caption='Uploaded Image', use_column_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="prediction-section">', unsafe_allow_html=True)
    st.markdown("### 🔍 Prediction Results")
    
    if uploaded_file is not None and model is not None:
        with st.spinner('Analyzing the image...'):
            try:
                disease, confidence = predict_image(image_pil, model)
                
                # Display results
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                
                # Display disease name with color coding
                if 'healthy' in disease.lower():
                    st.markdown(f'<div class="disease-name" style="color: #27ae60;">✅ {disease}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="confidence">Confidence: {confidence*100:.2f}%</div>', unsafe_allow_html=True)
                    st.success("🟢 The plant appears to be healthy!")
                else:
                    st.markdown(f'<div class="disease-name" style="color: #e74c3c;">⚠️ {disease}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="confidence">Confidence: {confidence*100:.2f}%</div>', unsafe_allow_html=True)
                    st.warning("🟡 Disease detected! Please consult an agricultural expert.")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Additional info
                st.markdown("---")
                st.markdown("### 💡 Recommendations")
                if 'healthy' in disease.lower():
                    st.info("🌱 Keep monitoring your plants regularly for early disease detection.")
                else:
                    st.info("🔬 Consult a plant pathologist for accurate diagnosis and treatment options.")
                
            except Exception as e:
                st.error(f"Error during prediction: {e}")
    elif uploaded_file is None:
        st.info("👆 Please upload an image to get predictions")
    else:
        st.warning("⚠️ Model not loaded. Please ensure 'plant_disease_model.h5' exists.")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; padding: 1rem;">
    <p>🌿 Developed with ❤️ using TensorFlow and Streamlit</p>
    <p style="font-size: 0.9rem;">For educational and research purposes only</p>
</div>
""", unsafe_allow_html=True)
