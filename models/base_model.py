from abc import ABC, abstractmethod
from typing import Dict, Any, List, Union
import numpy as np
import torch

class BaseOSODModel(ABC):
    """
    Abstract Base Class for OSOD benchmarking models.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.model_name = config.get("name", "UnknownModel")
        self.type = config.get("type", "unknown")
        
        self.model = None
        self._load_model()

    @abstractmethod
    def _load_model(self):
        """Initialize the model architecture and load weights."""
        pass

    @abstractmethod
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Run inference on an image.
        
        Args:
            image: RGB image as a numpy array (H, W, 3)
            text_prompt: For open-vocabulary models, the text categories to detect.
            
        Returns:
            Dict containing:
                - 'boxes': np.ndarray of shape (N, 4) in [x_min, y_min, x_max, y_max] format
                - 'scores': np.ndarray of shape (N,)
                - 'labels': np.ndarray of shape (N,) with integer class IDs (if closed-set)
                - 'labels_str': List[str] of predicted class names (if open-vocabulary)
                - 'masks': np.ndarray of shape (N, H, W) if applicable
        """
        pass
