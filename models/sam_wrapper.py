import torch
import numpy as np
from PIL import Image
from transformers import SamModel, SamProcessor
from typing import Dict, Any, List, Union
from .base_model import BaseOSODModel
from utils.logger import logger

class SAMWrapper(BaseOSODModel):
    def _load_model(self):
        # We will use the HuggingFace transformers implementation for SAM
        model_id = self.config.get("model_id", "facebook/sam-vit-huge")
        logger.info(f"Loading Segment Anything Model (SAM) [{model_id}] from HuggingFace on {self.device}...")
        
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("SAM loaded successfully.")

    @torch.no_grad()
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None, input_boxes: np.ndarray = None) -> Dict[str, np.ndarray]:
        """
        Runs SAM inference. SAM requires spatial prompts (boxes or points).
        If input_boxes are not provided, it will generate a generic grid or we can treat it as failing to detect without boxes.
        Usually, SAM is paired with a detector (like Grounded-SAM).
        """
        pil_image = Image.fromarray(image)
        
        if input_boxes is None or len(input_boxes) == 0:
            logger.warning("SAM requires spatial prompts (bounding boxes). No boxes provided. Returning empty.")
            return {
                "boxes": np.empty((0, 4)),
                "scores": np.empty((0,)),
                "labels": np.empty((0,)),
                "labels_str": [],
                "masks": np.empty((0, image.shape[0], image.shape[1]))
            }

        # Convert boxes to List[List[float]]
        boxes_list = input_boxes.tolist()
        
        inputs = self.processor(pil_image, input_boxes=[[boxes_list]], return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        
        # SAM outputs multiple masks per prompt (default 3), we take the one with the highest iou score
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0]
        scores = outputs.iou_scores[0].cpu().numpy()
        
        # Select best mask for each box
        best_mask_indices = scores.argmax(axis=1)
        
        final_masks = []
        for i, idx in enumerate(best_mask_indices):
            final_masks.append(masks[i, idx].numpy())
            
        final_masks = np.stack(final_masks)
        
        # Since SAM is class-agnostic, we just return the input boxes and dummy labels
        return {
            "boxes": input_boxes,
            "scores": scores[np.arange(len(scores)), best_mask_indices],
            "labels": np.zeros(len(input_boxes)),
            "labels_str": ["object"] * len(input_boxes),
            "masks": final_masks
        }
