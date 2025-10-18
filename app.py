import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import io
import base64
from utils.model_utils import load_model, preprocess_image, predict_disease
from utils.gradcam_utils import create_grad_model, compute_gradcam
from utils.visualization_utils import overlay_heatmap, interpret_heatmap, create_intensity_plot

# Page configuration
st.set_page_config(
    page_title="Skin Disease Classification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for medical theme
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        color: #1f77b4;
        border-bottom: 2px solid #e1e5e9;
        margin-bottom: 2rem;
    }
    .upload-section {
        border: 2px dashed #1f77b4;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .result-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
    }
    .confidence-bar {
        background-color: #e9ecef;
        border-radius: 5px;
        height: 20px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.grad_model = None
    st.session_state.model_loaded = False
    st.session_state.processed_image = None
    st.session_state.predicted_class_idx = None
    st.session_state.predicted_class = None
    st.session_state.predictions = None
    st.session_state.uploaded_image = None

# Class names for skin diseases
CLASS_NAMES = ["Psoriasis", "Lichen Planus", "Pityriasis Rubra Pilaris", "Pityriasis Rosea"]

def main():
    # Header
    st.markdown('<div class="main-header"><h1>🔬 Skin Disease Classification System</h1><p>AI-Powered Dermatological Analysis with Grad-CAM Visualization</p></div>', unsafe_allow_html=True)
    
    # Sidebar for model information and controls
    with st.sidebar:
        st.header("Model Information")
        st.write("**Architecture**: MobileNetV2")
        st.write("**Classes**: 4 Skin Diseases")
        st.write("**Input Size**: 224x224 pixels")
        
        st.header("Disease Classes")
        for i, disease in enumerate(CLASS_NAMES):
            st.write(f"{i+1}. {disease}")
        
        st.header("Analysis Features")
        st.write("✅ Disease Classification")
        st.write("✅ Confidence Scores")
        st.write("✅ Grad-CAM Heatmaps")
        st.write("✅ Intensity Analysis")
    
    # Load model
    if not st.session_state.model_loaded:
        with st.spinner("Loading AI Model..."):
            try:
                model_path = "attached_assets/Vishal_ mobilenetv2_skin_model_1760708934637.h5"
                st.session_state.model = load_model(model_path)
                st.session_state.grad_model = create_grad_model(st.session_state.model)
                st.session_state.model_loaded = True
                st.success("✅ AI Model loaded successfully!")
            except Exception as e:
                st.error(f"❌ Error loading model: {str(e)}")
                st.info("Please ensure the model file is available in the correct path.")
                return
    
    # File upload section
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a skin image for analysis",
        type=['png', 'jpg', 'jpeg'],
        help="Supported formats: PNG, JPG, JPEG. Recommended size: 224x224 pixels or larger."
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        # Store image in session state
        st.session_state.uploaded_image = image
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📸 Original Image")
            st.image(image, caption="Uploaded skin image", use_column_width=True)
        
        with col2:
            st.subheader("🔬 Analysis Results")
            
            with st.spinner("Analyzing image..."):
                try:
                    # Preprocess image
                    processed_image = preprocess_image(image)
                    
                    # Make prediction
                    predictions = predict_disease(st.session_state.model, processed_image)
                    predicted_class_idx = np.argmax(predictions)
                    predicted_class = CLASS_NAMES[predicted_class_idx]
                    confidence = predictions[0][predicted_class_idx]
                    
                    # Store in session state for Grad-CAM
                    st.session_state.processed_image = processed_image
                    st.session_state.predicted_class_idx = predicted_class_idx
                    st.session_state.predicted_class = predicted_class
                    st.session_state.predictions = predictions
                    
                    # Display prediction results
                    st.markdown(f'<div class="result-card">', unsafe_allow_html=True)
                    st.markdown(f"**Predicted Disease**: {predicted_class}")
                    st.markdown(f"**Confidence**: {confidence:.2%}")
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Display confidence scores for all classes
                    st.subheader("📊 Confidence Scores")
                    for i, (class_name, score) in enumerate(zip(CLASS_NAMES, predictions[0])):
                        st.write(f"**{class_name}**: {score:.2%}")
                        st.progress(float(score))
                
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
        
        # Grad-CAM Analysis Section
        st.markdown("---")
        st.header("🎯 Grad-CAM Visual Explanation")
        st.write("Understanding what the AI model focuses on when making predictions")
        
        if st.button("Generate Grad-CAM Analysis", type="primary"):
            with st.spinner("Generating Grad-CAM heatmap..."):
                try:
                    # Check if we have the necessary data
                    if st.session_state.processed_image is None or st.session_state.predicted_class_idx is None:
                        st.error("❌ Please upload and analyze an image first before generating Grad-CAM.")
                    else:
                        # Compute Grad-CAM
                        heatmap = compute_gradcam(
                            st.session_state.processed_image, 
                            st.session_state.grad_model, 
                            st.session_state.predicted_class_idx
                        )
                        
                        # Create visualizations
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📸 Original vs Grad-CAM")
                            # Convert PIL to cv2 format for overlay
                            img_array = np.array(st.session_state.uploaded_image)
                            overlay_img = overlay_heatmap(img_array, heatmap)
                            
                            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                            ax1.imshow(st.session_state.uploaded_image)
                            ax1.set_title("Original Image")
                            ax1.axis('off')
                            
                            ax2.imshow(overlay_img)
                            ax2.set_title(f"Grad-CAM: {st.session_state.predicted_class}")
                            ax2.axis('off')
                            
                            st.pyplot(fig)
                            plt.close()
                        
                        with col2:
                            st.subheader("🌡️ Intensity Analysis")
                            
                            # Interpret heatmap intensity
                            intensity_stats = interpret_heatmap(heatmap)
                            
                            st.write("**Activation Level Breakdown:**")
                            st.write(f"🔵 Low Activation: {intensity_stats['low_count']:,} pixels")
                            st.write(f"🟡 Medium Activation: {intensity_stats['medium_count']:,} pixels")
                            st.write(f"🔴 High Activation: {intensity_stats['high_count']:,} pixels")
                            
                            # Create intensity plot
                            intensity_fig = create_intensity_plot(heatmap)
                            st.pyplot(intensity_fig)
                            plt.close()
                        
                        # Additional Analysis
                        st.subheader("📋 Analysis Summary")
                        total_pixels = intensity_stats['low_count'] + intensity_stats['medium_count'] + intensity_stats['high_count']
                        high_activation_ratio = intensity_stats['high_count'] / total_pixels * 100
                        
                        if high_activation_ratio > 15:
                            st.info("🔍 **High Focus Areas Detected**: The model shows strong attention to specific regions, indicating confident feature detection.")
                        elif high_activation_ratio > 5:
                            st.info("🔍 **Moderate Focus**: The model shows moderate attention across the image.")
                        else:
                            st.warning("🔍 **Diffuse Attention**: The model's attention is spread across the image. Consider uploading a clearer image.")
                        
                except Exception as e:
                    st.error(f"❌ Error generating Grad-CAM: {str(e)}")
        
        # Medical Disclaimer
        st.markdown("---")
        st.warning("⚠️ **Medical Disclaimer**: This tool is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis or treatment. Always consult with a qualified healthcare provider for medical concerns.")

if __name__ == "__main__":
    main()
