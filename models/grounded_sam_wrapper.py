import torch
import numpy as np
from typing import Dict, Any, List, Union
from .base_model import BaseOSODModel
from .grounding_dino_wrapper import GroundingDINOWrapper
from .sam_wrapper import SAMWrapper
from utils.logger import logger

class GroundedSAMWrapper(BaseOSODModel):
    def _load_model(self):
        logger.info("Loading Grounded-SAM (Grounding DINO + SAM pipeline)...")
        
        # Instantiate sub-models
        # We pass the same config down, they will extract their respective keys if needed, 
        # but normally we'd separate configs. We'll just patch the config dynamically here.
        gdino_config = self.config.copy()
        gdino_config["model_id"] = self.config.get("gdino_model_id", "IDEA-Research/grounding-dino-tiny")
        self.detector = GroundingDINOWrapper(gdino_config)
        
        sam_config = self.config.copy()
        sam_config["model_id"] = self.config.get("sam_model_id", "facebook/sam-vit-huge")
        self.segmenter = SAMWrapper(sam_config)
        
        logger.info("Grounded-SAM loaded successfully.")

    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Runs pipeline: Grounding DINO -> Bounding Boxes -> SAM -> Segmentation Masks
        """
        # Step 1: Detect bounding boxes with Grounding DINO
        det_results = self.detector.predict(image, text_prompt)
        
        boxes = det_results["boxes"]
        
        if len(boxes) == 0:
            return det_results  # No objects found, masks is already None
            
        # Step 2: Segment using SAM with boxes as prompts
        seg_results = self.segmenter.predict(image, input_boxes=boxes)
        
        # Step 3: Combine results
        return {
            "boxes": boxes,
            "scores": det_results["scores"],
            "labels": det_results["labels"],
            "labels_str": det_results["labels_str"],
            "masks": seg_results["masks"]
        }
