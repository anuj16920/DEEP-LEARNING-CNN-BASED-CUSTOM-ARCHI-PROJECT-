"""
MediNet-X Web Interface
Streamlit app for pneumonia detection
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from medinex_architecture import build_medinex, FocalLoss
from config import DATA_CONFIG


# Page config
st.set_page_config(
    page_title="MediNet-X | Pneumonia Detection",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .pneumonia {
        background: linear-gradient(135deg, #ff6b6b, #ee5a5a);
        color: white;
    }
    .normal {
        background: linear-gradient(135deg, #51cf66, #37b24d);
        color: white;
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .stProgress > div > div {
        background-color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load MediNet-X model"""
    model_path = Path('models') / 'best_model.h5'
    
    if not model_path.exists():
        return None
    
    custom_objects = {
        'FocalLoss': FocalLoss,
        'SqueezeExcite': 'src.medinex_architecture.SqueezeExcite',
        'StochasticDepth': 'src.medinex_architecture.StochasticDepth',
        'MultiScaleDilatedConv': 'src.medinex_architecture.MultiScaleDilatedConv',
        'WindowAttention': 'src.medinex_architecture.WindowAttention',
        'ASPP': 'src.medinex_architecture.ASPP'
    }
    
    model = tf.keras.models.load_model(
        str(model_path),
        custom_objects=custom_objects
    )
    
    return model


def preprocess_image(image):
    """Preprocess image for prediction"""
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize
    image = image.resize(DATA_CONFIG['img_size'])
    
    # Convert to array and normalize
    img_array = np.array(image) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def predict(model, img_array):
    """Make prediction with uncertainty estimation"""
    # Monte Carlo Dropout for uncertainty
    predictions = []
    for _ in range(10):
        pred = model(img_array, training=True)  # Enable dropout
        predictions.append(pred[0][0])
    
    mean_pred = np.mean(predictions)
    std_pred = np.std(predictions)
    
    diagnosis = "PNEUMONIA" if mean_pred > 0.5 else "NORMAL"
    confidence = mean_pred if diagnosis == "PNEUMONIA" else 1 - mean_pred
    
    return diagnosis, confidence, mean_pred, std_pred


def main():
    # Header
    st.markdown('<p class="main-header">🩺 MediNet-X</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced AI-Powered Pneumonia Detection</p>', unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("❌ Model not found! Please train the model first.")
        st.info("Run: `python src/train_model.py`")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.info("""
        **MediNet-X** is a state-of-the-art deep learning model for pneumonia detection from chest X-rays.
        
        **Architecture:**
        - Multi-scale convolutions
        - Attention mechanisms
        - Hybrid CNN-Transformer
        
        **Accuracy:** >90% on test set
        """)
        
        st.header("📊 Model Stats")
        st.metric("Parameters", "~10M")
        st.metric("Input Size", "224×224")
        st.metric("Classes", "2 (Normal/Pneumonia)")
        
        st.header("⚠️ Disclaimer")
        st.warning("""
        This tool is for educational purposes only.
        Always consult a healthcare professional for medical diagnosis.
        """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload X-Ray")
        
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a frontal chest X-ray image"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-Ray", use_container_width=True)
            
            if st.button("🔍 Analyze X-Ray", type="primary", use_container_width=True):
                with st.spinner("Analyzing... Please wait."):
                    # Preprocess
                    img_array = preprocess_image(image)
                    
                    # Predict
                    diagnosis, confidence, raw_prob, uncertainty = predict(model, img_array)
                    
                    # Store in session state
                    st.session_state.diagnosis = diagnosis
                    st.session_state.confidence = confidence
                    st.session_state.raw_prob = raw_prob
                    st.session_state.uncertainty = uncertainty
    
    with col2:
        st.header("📊 Diagnosis Results")
        
        if 'diagnosis' in st.session_state:
            diagnosis = st.session_state.diagnosis
            confidence = st.session_state.confidence
            uncertainty = st.session_state.uncertainty
            
            # Result box
            if diagnosis == "PNEUMONIA":
                st.markdown(f"""
                <div class="result-box pneumonia">
                    <h2>⚠️ PNEUMONIA DETECTED</h2>
                    <h3>Confidence: {confidence*100:.1f}%</h3>
                    <p>Uncertainty: ±{uncertainty*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.error("""
                **Recommendation:** This X-ray shows signs consistent with pneumonia.
                Please consult a healthcare professional immediately for proper diagnosis and treatment.
                """)
            else:
                st.markdown(f"""
                <div class="result-box normal">
                    <h2>✅ NORMAL</h2>
                    <h3>Confidence: {confidence*100:.1f}%</h3>
                    <p>Uncertainty: ±{uncertainty*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.success("""
                **Result:** No signs of pneumonia detected in this X-ray.
                However, always consult a doctor for medical concerns.
                """)
            
            # Confidence meter
            st.subheader("Confidence Score")
            st.progress(float(confidence))
            st.caption(f"Model confidence: {confidence*100:.2f}%")
            
            # Uncertainty indicator
            st.subheader("Prediction Uncertainty")
            uncertainty_color = "green" if uncertainty < 0.1 else "orange" if uncertainty < 0.2 else "red"
            st.markdown(f"<span style='color:{uncertainty_color}'>±{uncertainty*100:.1f}%</span>", 
                       unsafe_allow_html=True)
            st.caption("Lower uncertainty indicates more confident prediction")
            
            # Technical details
            with st.expander("🔧 Technical Details"):
                st.write(f"**Raw Probability:** {st.session_state.raw_prob:.4f}")
                st.write(f"**Threshold:** 0.5")
                st.write(f"**Model:** MediNet-X")
                st.write(f"**Input Shape:** 224×224×3")
                
                if diagnosis == "PNEUMONIA":
                    st.write("**Interpretation:** Probability > 0.5 indicates pneumonia")
                else:
                    st.write("**Interpretation:** Probability ≤ 0.5 indicates normal")
        else:
            st.info("👆 Upload an X-ray image and click 'Analyze X-Ray' to see results")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p><strong>MediNet-X v1.0</strong> | Built with TensorFlow & Streamlit</p>
        <p>For educational and research purposes only.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()