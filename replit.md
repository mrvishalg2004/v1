# Skin Disease Classification Application

## Overview

This is a medical image analysis application built with Streamlit that uses deep learning to classify skin diseases from uploaded images. The system leverages a pre-trained MobileNetV2 model for classification and implements Grad-CAM (Gradient-weighted Class Activation Mapping) to provide visual explanations of the model's predictions. The application aims to assist in dermatological diagnosis by highlighting regions of interest in skin images that contribute most to the classification decision.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Framework**: Streamlit
- **Rationale**: Streamlit provides rapid prototyping for data science and ML applications with minimal frontend code
- **Layout**: Wide layout with expandable sidebar for controls and settings
- **Styling**: Custom CSS for medical-themed UI with professional color scheme (#1f77b4 blue accent)
- **Components**: File uploader, result cards, confidence visualizations, and interactive image displays

### Backend Architecture

**Core Framework**: TensorFlow/Keras
- **Model**: MobileNetV2-based transfer learning model
- **Input Processing**: 224x224 RGB images with normalization to [0,1] range
- **Prediction Pipeline**: Image upload → preprocessing → model inference → Grad-CAM visualization → results display

**Modular Structure**:
1. **model_utils.py**: Handles model loading, image preprocessing, and disease prediction
2. **gradcam_utils.py**: Implements Grad-CAM computation for explainable AI
3. **visualization_utils.py**: Creates heatmap overlays and intensity analysis

**Design Decisions**:
- Separation of concerns through utility modules for maintainability
- Error handling with fallback mechanisms (e.g., finding alternative convolutional layers if target layer doesn't exist)
- Support for multiple image formats (RGB, RGBA, grayscale) with automatic conversion

### Data Storage

**Model Storage**: Pre-trained model stored as `.h5` file (Keras format)
- **Location**: Referenced from Google Drive in development (`/content/drive/MyDrive/models/`)
- **Loading**: TensorFlow's `load_model()` function for complete model reconstruction
- **Update Mechanism**: Models can be retrained and saved back to storage

**No Database**: Application is stateless - processes images on-demand without persistent storage of user data or predictions

### Explainable AI Architecture

**Grad-CAM Implementation**:
- **Target Layer**: Automatically selects convolutional layers (defaults to "Conv_1", falls back to last conv layer)
- **Computation**: Uses gradient information to create class-discriminative localization maps
- **Visualization**: Overlays heatmaps on original images using configurable opacity and colormaps (default: JET colormap)
- **Analysis**: Provides intensity distribution metrics to interpret model focus areas

**Benefits**:
- Medical professionals can verify if the model focuses on clinically relevant regions
- Builds trust through transparency in AI decision-making
- Helps identify potential model biases or errors

### Image Processing Pipeline

**Preprocessing Steps**:
1. Format conversion (RGBA→RGB, Grayscale→RGB)
2. Resizing to 224x224 (MobileNetV2 input requirement)
3. Normalization to [0,1] range
4. Batch dimension expansion for model input

**Post-processing**:
1. Heatmap generation via Grad-CAM
2. Heatmap resizing to match original image dimensions
3. Colormap application and overlay with configurable transparency
4. Intensity analysis for interpretation

## External Dependencies

### Machine Learning Framework
- **TensorFlow**: Core deep learning framework for model inference and Grad-CAM computation
- **Keras**: High-level API for model loading and manipulation

### Image Processing
- **OpenCV (cv2)**: Image resizing, color space conversion, heatmap colorization
- **PIL (Pillow)**: Image loading and format handling
- **NumPy**: Array operations and numerical computations

### Web Framework
- **Streamlit**: Web application framework for interactive UI

### Visualization
- **Matplotlib**: Plotting library for intensity distribution analysis and visualization components

### Cloud Storage (Development)
- **Google Drive**: Model storage and dataset access during development/training phase
- **Note**: Production deployment would require alternative model hosting solution (cloud storage bucket, model registry, or local file system)

### Pre-trained Model
- **MobileNetV2**: Transfer learning base architecture optimized for mobile and edge devices
- **Training Data**: Custom skin disease dataset with multiple condition classes (e.g., Lichen Planus as evidenced in test examples)
- **Input Specification**: 224x224x3 RGB images