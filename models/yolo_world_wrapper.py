import torch
import numpy as np
from typing import Dict, Any, List, Union
from ultralytics import YOLO
from .base_model import BaseOSODModel
from utils.logger import logger

class YOLOWorldWrapper(BaseOSODModel):
    def _load_model(self):
        # We will use ultralytics YOLO-World implementation as it's the official state-of-the-art port
        model_id = self.config.get("model_id", "yolov8s-world.pt")
        logger.info(f"Loading YOLO-World ({model_id}) via Ultralytics on {self.device}...")
        
        self.model = YOLO(model_id)
        
        # YOLO ultralytics automatically handles device placement internally 
        # but we can set it for predictions
        self.confidence_threshold = self.config.get("confidence_threshold", 0.1)
        logger.info("YOLO-World loaded successfully.")

    @torch.no_grad()
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Runs open-vocabulary inference using YOLO-World.
        """
        if text_prompt is None:
            raise ValueError("YOLO-World requires a text_prompt for open-vocabulary detection.")
            
        if isinstance(text_prompt, str):
            text_prompt = [text_prompt]
            
        # YOLO-World requires setting the classes dynamically before inference
        self.model.set_classes(text_prompt)
        
        # Run inference
        # OpenCV format is BGR natively, but ultralytics handles RGB np arrays fine 
        # (it assumes BGR if using cv2 directly, but since we passed an RGB numpy array, 
        # we'll let it process. To be safe, ultralytics expects RGB in some PIL paths and BGR in cv2)
        results = self.model.predict(image, conf=self.confidence_threshold, device=self.device, verbose=False)[0]
        
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        labels_idx = results.boxes.cls.cpu().numpy().astype(int)
        
        labels_str = [text_prompt[idx] for idx in labels_idx]
        
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels_idx,
            "labels_str": labels_str,
            "masks": None
        }
