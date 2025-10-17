import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Model

def create_grad_model(base_model, target_layer_name="Conv_1"):
    """
    Create a model for Grad-CAM computation.
    
    Args:
        base_model (tf.keras.Model): The original trained model
        target_layer_name (str): Name of the target convolutional layer
        
    Returns:
        tf.keras.Model: Model for Grad-CAM computation
    """
    try:
        # Get the target layer
        target_layer = base_model.get_layer(target_layer_name)
        
        # Create grad model
        grad_model = Model(
            inputs=base_model.input,
            outputs=[target_layer.output, base_model.output]
        )
        
        return grad_model
        
    except Exception as e:
        # If Conv_1 doesn't exist, try to find the last convolutional layer
        try:
            conv_layers = []
            for layer in base_model.layers:
                if 'conv' in layer.name.lower():
                    conv_layers.append(layer.name)
            
            if conv_layers:
                target_layer_name = conv_layers[-1]  # Use last conv layer
                target_layer = base_model.get_layer(target_layer_name)
                grad_model = Model(
                    inputs=base_model.input,
                    outputs=[target_layer.output, base_model.output]
                )
                return grad_model
            else:
                raise Exception("No convolutional layers found in the model")
                
        except Exception as fallback_e:
            raise Exception(f"Failed to create Grad-CAM model: {str(e)}. Fallback error: {str(fallback_e)}")

def compute_gradcam(image, grad_model, class_index):
    """
    Compute Grad-CAM heatmap for a given image and class.
    
    Args:
        image (numpy.ndarray): Preprocessed input image
        grad_model (tf.keras.Model): Grad-CAM model
        class_index (int): Index of the target class
        
    Returns:
        numpy.ndarray: Grad-CAM heatmap
    """
    try:
        # Convert image to tensor if needed
        image_tensor = tf.convert_to_tensor(image)
        
        with tf.GradientTape() as tape:
            # Get the activations of the last conv layer and the predictions
            outputs = grad_model(image_tensor)
            
            # Handle different output formats
            if isinstance(outputs, (list, tuple)):
                conv_outputs = outputs[0]
                predictions = outputs[1]
            else:
                raise Exception("Unexpected model output format")
            
            # Get the score for the predicted class
            loss = predictions[:, class_index]
        
        # Compute gradients of the target class w.r.t. feature maps
        grads = tape.gradient(loss, conv_outputs)
        
        # Check if gradients were computed
        if grads is None:
            raise Exception("Gradients could not be computed. Check model configuration.")
        
        # Pool the gradients across the spatial dimensions
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Get the activations of the last conv layer (remove batch dimension)
        conv_outputs = conv_outputs[0]
        
        # Multiply each channel in the feature map array by its importance weight
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Convert to numpy array
        heatmap = heatmap.numpy()
        
        # Apply ReLU to the heatmap
        heatmap = np.maximum(heatmap, 0)
        
        # Normalize the heatmap
        max_heat = np.max(heatmap)
        if max_heat != 0:
            heatmap /= max_heat
        
        return heatmap
        
    except Exception as e:
        raise Exception(f"Failed to compute Grad-CAM: {str(e)}")

def resize_heatmap(heatmap, target_size):
    """
    Resize heatmap to match the original image size.
    
    Args:
        heatmap (numpy.ndarray): Grad-CAM heatmap
        target_size (tuple): Target size (width, height)
        
    Returns:
        numpy.ndarray: Resized heatmap
    """
    import cv2
    
    try:
        # Resize heatmap to match image dimensions
        heatmap_resized = cv2.resize(heatmap, target_size)
        return heatmap_resized
    except Exception as e:
        raise Exception(f"Failed to resize heatmap: {str(e)}")
