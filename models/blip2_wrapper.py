import torch
import numpy as np
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from typing import Dict, Any, List, Union
from .base_model import BaseOSODModel
from utils.logger import logger

class BLIP2Wrapper(BaseOSODModel):
    def _load_model(self):
        model_id = self.config.get("model_id", "Salesforce/blip2-opt-2.7b")
        logger.info(f"Loading BLIP-2 ({model_id}) from HuggingFace on {self.device}...")
        
        # We load in torch.float16 to save memory as BLIP-2 is huge
        dtype = torch.float16 if "cuda" in str(self.device) else torch.float32
        
        self.processor = Blip2Processor.from_pretrained(model_id)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype
        )
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("BLIP-2 loaded successfully.")

    @torch.no_grad()
    def predict(self, image: np.ndarray, text_prompt: Union[str, List[str]] = None) -> Dict[str, np.ndarray]:
        """
        BLIP-2 is a multimodal LLM, not a standard detector. 
        We use it for visual question answering to verify presence of objects.
        It does NOT generate bounding boxes by default, so we return empty boxes 
        and use the generated text as labels.
        """
        pil_image = Image.fromarray(image)
        
        if text_prompt is None:
            prompt = "Question: What objects are in this image? Answer:"
        elif isinstance(text_prompt, list):
            obj_list = ", ".join(text_prompt)
            prompt = f"Question: Are there any of the following objects in this image: {obj_list}? Answer:"
        else:
            prompt = f"Question: {text_prompt} Answer:"
            
        inputs = self.processor(pil_image, text=prompt, return_tensors="pt").to(self.device, self.model.dtype)
        
        generated_ids = self.model.generate(**inputs, max_new_tokens=20)
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        logger.debug(f"BLIP-2 output: {generated_text}")
        
        # BLIP-2 does not return boxes natively
        return {
            "boxes": np.empty((0, 4)),
            "scores": np.empty((0,)),
            "labels": np.empty((0,)),
            "labels_str": [generated_text],
            "masks": None
        }
