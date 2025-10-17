import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def overlay_heatmap(image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap on the original image.
    
    Args:
        image (numpy.ndarray): Original image
        heatmap (numpy.ndarray): Grad-CAM heatmap
        alpha (float): Transparency factor for overlay
        colormap: OpenCV colormap for heatmap visualization
        
    Returns:
        numpy.ndarray: Image with overlayed heatmap
    """
    try:
        # Ensure image is in correct format
        if isinstance(image, np.ndarray) and image.dtype != np.uint8:
            if image.max() <= 1.0:  # Normalized image
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        # Resize heatmap to match image dimensions
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert heatmap to uint8 and apply colormap
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        
        # Convert BGR to RGB for matplotlib compatibility
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay heatmap on original image
        overlayed_image = cv2.addWeighted(image, alpha, heatmap_colored, 1 - alpha, 0)
        
        return overlayed_image
        
    except Exception as e:
        raise Exception(f"Failed to overlay heatmap: {str(e)}")

def interpret_heatmap(heatmap):
    """
    Analyze the intensity distribution of the Grad-CAM heatmap.
    
    Args:
        heatmap (numpy.ndarray): Grad-CAM heatmap
        
    Returns:
        dict: Dictionary containing intensity statistics
    """
    try:
        # Normalize heatmap to [0, 1] range
        heatmap_normalized = cv2.normalize(heatmap, None, 0, 1, cv2.NORM_MINMAX)
        
        # Define intensity thresholds
        low_threshold = 0.3
        high_threshold = 0.7
        
        # Count pixels in each intensity range
        low_intensity_mask = (heatmap_normalized >= 0.0) & (heatmap_normalized < low_threshold)
        medium_intensity_mask = (heatmap_normalized >= low_threshold) & (heatmap_normalized < high_threshold)
        high_intensity_mask = (heatmap_normalized >= high_threshold)
        
        low_count = np.sum(low_intensity_mask)
        medium_count = np.sum(medium_intensity_mask)
        high_count = np.sum(high_intensity_mask)
        
        total_pixels = heatmap_normalized.size
        
        # Calculate percentages
        low_percentage = (low_count / total_pixels) * 100
        medium_percentage = (medium_count / total_pixels) * 100
        high_percentage = (high_count / total_pixels) * 100
        
        return {
            'low_count': low_count,
            'medium_count': medium_count,
            'high_count': high_count,
            'low_percentage': low_percentage,
            'medium_percentage': medium_percentage,
            'high_percentage': high_percentage,
            'total_pixels': total_pixels,
            'heatmap_normalized': heatmap_normalized
        }
        
    except Exception as e:
        raise Exception(f"Failed to interpret heatmap: {str(e)}")

def create_intensity_plot(heatmap):
    """
    Create a visualization of heatmap intensity levels.
    
    Args:
        heatmap (numpy.ndarray): Grad-CAM heatmap
        
    Returns:
        matplotlib.figure.Figure: Figure with intensity visualization
    """
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Normalize heatmap
        heatmap_normalized = cv2.normalize(heatmap, None, 0, 1, cv2.NORM_MINMAX)
        
        # Display heatmap with colorbar
        im = ax1.imshow(heatmap_normalized, cmap='jet', vmin=0, vmax=1)
        ax1.set_title('Grad-CAM Heatmap\nIntensity Levels')
        ax1.axis('off')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
        cbar.set_label('Activation Intensity', rotation=270, labelpad=20)
        
        # Create histogram of intensity values
        ax2.hist(heatmap_normalized.flatten(), bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax2.axvline(x=0.3, color='green', linestyle='--', label='Low/Medium Threshold')
        ax2.axvline(x=0.7, color='red', linestyle='--', label='Medium/High Threshold')
        ax2.set_xlabel('Activation Intensity')
        ax2.set_ylabel('Pixel Count')
        ax2.set_title('Intensity Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        raise Exception(f"Failed to create intensity plot: {str(e)}")

def create_comparison_plot(original_image, heatmap_overlay, predicted_class):
    """
    Create a side-by-side comparison of original image and Grad-CAM overlay.
    
    Args:
        original_image (numpy.ndarray): Original image
        heatmap_overlay (numpy.ndarray): Image with Grad-CAM overlay
        predicted_class (str): Predicted disease class
        
    Returns:
        matplotlib.figure.Figure: Comparison figure
    """
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Display original image
        ax1.imshow(original_image)
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        # Display Grad-CAM overlay
        ax2.imshow(heatmap_overlay)
        ax2.set_title(f'Grad-CAM: {predicted_class}')
        ax2.axis('off')
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        raise Exception(f"Failed to create comparison plot: {str(e)}")
