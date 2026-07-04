import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List

def draw_boxes_and_masks(image: np.ndarray, predictions: Dict[str, np.ndarray], confidence_threshold: float = 0.3) -> np.ndarray:
    """
    Draws bounding boxes, labels, and masks onto an image.
    Args:
        image: RGB numpy array.
        predictions: Dict containing 'boxes', 'scores', 'labels_str', and optionally 'masks'.
    Returns:
        Annotated RGB image.
    """
    annotated_img = image.copy()
    boxes = predictions.get("boxes", [])
    scores = predictions.get("scores", [])
    labels_str = predictions.get("labels_str", [])
    masks = predictions.get("masks", None)
    
    # Generate random colors for classes
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(max(100, len(set(labels_str)) if len(labels_str) > 0 else 1), 3), dtype=np.uint8)
    
    # Create label to color mapping
    unique_labels = list(set(labels_str))
    label_to_color = {label: [int(c) for c in colors[i]] for i, label in enumerate(unique_labels)}
    
    for i in range(len(boxes)):
        if scores[i] < confidence_threshold:
            continue
            
        x_min, y_min, x_max, y_max = map(int, boxes[i])
        label = labels_str[i]
        score = scores[i]
        color = label_to_color[label]
        
        # Draw Mask
        if masks is not None and len(masks) > i:
            mask = masks[i]
            # Create a colored mask
            colored_mask = np.zeros_like(annotated_img)
            for c in range(3):
                colored_mask[:, :, c] = mask * color[c]
            
            # Blend
            annotated_img = cv2.addWeighted(annotated_img, 1.0, colored_mask, 0.5, 0)
            
        # Draw BBox
        cv2.rectangle(annotated_img, (x_min, y_min), (x_max, y_max), color, 2)
        
        # Draw Label
        text = f"{label}: {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated_img, (x_min, y_min - text_height - baseline), (x_min + text_width, y_min), color, -1)
        cv2.putText(annotated_img, text, (x_min, y_min - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
    return annotated_img

def plot_image_grid(images: List[np.ndarray], titles: List[str] = None, save_path: str = None):
    """
    Plots a grid of images for visualization comparison.
    """
    n = len(images)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    
    for i in range(n):
        axes[i].imshow(images[i])
        axes[i].axis('off')
        if titles and i < len(titles):
            axes[i].set_title(titles[i])
            
    # Hide empty subplots
    for i in range(n, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()
