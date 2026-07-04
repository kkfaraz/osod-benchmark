import torch
import numpy as np
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.transforms import functional as F
from typing import Dict, Any, List, Union
from .base_model import BaseOSODModel
from utils.logger import logger

class MaskRCNNWrapper(BaseOSODModel):
    def _load_model(self):
        logger.info(f"Loading Mask R-CNN from torchvision on {self.device}...")
        
        # Load weights and model
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = maskrcnn_resnet50_fpn(weights=weights)
        self.model.to(self.device)
        self.model.eval()
        
        # Save transforms and class categories for COCO
        self.preprocess = weights.transforms()
        self.categories = weights.meta["categories"]
        self.score_threshold = self.config.get("score_threshold", 0.5)
        
        logger.info("Mask R-CNN loaded successfully.")

    @torch.no_grad()
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Runs inference. Text prompt is ignored for Mask R-CNN as it is a closed-set model.
        """
        # Convert image to tensor (C, H, W) in [0, 1] range as expected by torchvision models
        # Note: image is expected to be RGB
        tensor_img = F.to_tensor(image).to(self.device)
        
        predictions = self.model([tensor_img])[0]
        
        # Filter by threshold
        keep = predictions["scores"] > self.score_threshold
        
        boxes = predictions["boxes"][keep].cpu().numpy()
        scores = predictions["scores"][keep].cpu().numpy()
        labels = predictions["labels"][keep].cpu().numpy()
        masks = predictions["masks"][keep].squeeze(1).cpu().numpy()
        
        # Convert label indices to string names based on COCO categories
        labels_str = [self.categories[label_idx] for label_idx in labels]
        
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "labels_str": labels_str,
            "masks": masks
        }
