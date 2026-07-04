import torch
import numpy as np
from PIL import Image
from transformers import DetrImageProcessor, DetrForObjectDetection
from typing import Dict, Any, List, Union
from .base_model import BaseOSODModel
from utils.logger import logger

class DETRWrapper(BaseOSODModel):
    def _load_model(self):
        model_id = self.config.get("model_id", "facebook/detr-resnet-50")
        logger.info(f"Loading DETR ({model_id}) from HuggingFace on {self.device}...")
        
        self.processor = DetrImageProcessor.from_pretrained(model_id)
        self.model = DetrForObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        
        self.score_threshold = self.config.get("score_threshold", 0.7)
        logger.info("DETR loaded successfully.")

    @torch.no_grad()
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Runs inference. Text prompt is ignored for DETR as it is a closed-set model.
        """
        # Convert numpy RGB image to PIL
        pil_image = Image.fromarray(image)
        
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        
        # Target sizes for post-processing bounding boxes to original image size
        target_sizes = torch.tensor([pil_image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self.score_threshold
        )[0]
        
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results["labels"].cpu().numpy()
        
        # DETR natively maps label ids to strings in model.config.id2label
        labels_str = [self.model.config.id2label[label_idx.item()] for label_idx in labels]
        
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "labels_str": labels_str,
            "masks": None  # Vanilla DETR does not produce masks
        }
