import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

def load_model(model_path):
    """
    Load the pre-trained MobileNetV2 skin disease classification model.
    
    Args:
        model_path (str): Path to the saved model file
        
    Returns:
        tf.keras.Model: Loaded model
    """
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        raise Exception(f"Failed to load model from {model_path}: {str(e)}")

def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess image for MobileNetV2 input.
    
    Args:
        image (PIL.Image or numpy.ndarray): Input image
        target_size (tuple): Target size for resizing
        
    Returns:
        numpy.ndarray: Preprocessed image array
    """
    try:
        # Convert PIL Image to numpy array if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Ensure image is in RGB format
        if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:  # Already RGB
            pass
        elif len(image.shape) == 2:  # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Resize to target size
        image = cv2.resize(image, target_size)
        
        # Normalize pixel values to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
        
    except Exception as e:
        raise Exception(f"Failed to preprocess image: {str(e)}")

def predict_disease(model, processed_image):
    """
    Make disease prediction using the loaded model.
    
    Args:
        model (tf.keras.Model): Loaded model
        processed_image (numpy.ndarray): Preprocessed image
        
    Returns:
        numpy.ndarray: Prediction probabilities
    """
    try:
        predictions = model.predict(processed_image, verbose=0)
        return predictions
    except Exception as e:
        raise Exception(f"Failed to make prediction: {str(e)}")

def get_model_layers(model):
    """
    Get information about model layers.
    
    Args:
        model (tf.keras.Model): Loaded model
        
    Returns:
        list: List of layer names
    """
    return [layer.name for layer in model.layers]
