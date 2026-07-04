import os
import cv2
import numpy as np
from typing import Dict, List, Any
from glob import glob
from .base_dataset import BaseDataset
from utils.logger import logger

class CustomDataset(BaseDataset):
    def __init__(self, root_dir: str, split: str = None, annotation_file: str = None):
        super().__init__(root_dir, split, annotation_file)

    def _load_annotations(self):
        logger.info(f"Loading custom image dataset from {self.root_dir}")
        
        # Load all images in the directory
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        self.image_paths = []
        for ext in valid_extensions:
            self.image_paths.extend(glob(os.path.join(self.root_dir, f'*{ext}')))
            self.image_paths.extend(glob(os.path.join(self.root_dir, f'*{ext.upper()}')))
            
        self.image_paths = sorted(self.image_paths)
        
        # Dummy classes since custom datasets typically lack annotations
        self.classes = {0: "object"}
        logger.info(f"Loaded {len(self.image_paths)} images.")

    def get_image(self, idx: int) -> np.ndarray:
        img_path = self.image_paths[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_image_info(self, idx: int) -> Dict[str, Any]:
        return {
            "id": idx,
            "file_name": os.path.basename(self.image_paths[idx])
        }

    def get_ground_truth(self, idx: int) -> Dict[str, Any]:
        """Custom dataset has no ground truth."""
        return {
            "image_id": idx,
            "boxes": np.empty((0, 4)),
            "labels": np.empty((0,))
        }

    def evaluate(self, predictions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Custom unannotated datasets cannot be quantitatively evaluated."""
        logger.warning("CustomDataset has no ground truth. Skipping quantitative evaluation.")
        return {}

    def __len__(self) -> int:
        return len(self.image_paths)
