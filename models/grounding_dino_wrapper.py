import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from typing import Dict, Any, List, Union
from .base_model import BaseOSODModel
from utils.logger import logger

class GroundingDINOWrapper(BaseOSODModel):
    def _load_model(self):
        model_id = self.config.get("model_id", "IDEA-Research/grounding-dino-tiny")
        logger.info(f"Loading Grounding DINO ({model_id}) from HuggingFace on {self.device}...")
        
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        
        self.box_threshold = self.config.get("box_threshold", 0.3)
        self.text_threshold = self.config.get("text_threshold", 0.25)
        logger.info("Grounding DINO loaded successfully.")

    @torch.no_grad()
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Runs open-vocabulary inference using Grounding DINO.
        """
        if text_prompt is None:
            raise ValueError("Grounding DINO requires a text_prompt for open-vocabulary detection.")
            
        # Grounding DINO expects a single string with categories separated by dots
        if isinstance(text_prompt, list):
            text_prompt_str = ". ".join(text_prompt) + "."
        else:
            text_prompt_str = text_prompt if text_prompt.endswith(".") else text_prompt + "."

        pil_image = Image.fromarray(image)
        
        inputs = self.processor(images=pil_image, text=text_prompt_str, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        
        target_sizes = torch.tensor([pil_image.size[::-1]]).to(self.device)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=target_sizes
        )[0]
        
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels_str = results["labels"]  # List of strings from Grounding DINO
        
        # Grounding DINO doesn't output integer labels, so we return -1s
        labels = np.full(len(boxes), -1)
        
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "labels_str": labels_str,
            "masks": None
        }
