import os
import cv2
import numpy as np
from typing import Dict, List, Any
try:
    from lvis import LVIS, LVISEval
except ImportError:
    LVIS, LVISEval = None, None
from .base_dataset import BaseDataset
from utils.logger import logger

class LVISDataset(BaseDataset):
    def __init__(self, root_dir: str, split: str, annotation_file: str):
        if LVIS is None:
            raise ImportError("Please install lvis using 'pip install lvis'")
        super().__init__(root_dir, split, annotation_file)
        
    def _load_annotations(self):
        logger.info(f"Loading LVIS annotations from {self.annotation_file}")
        if not os.path.exists(self.annotation_file):
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")
        
        self.lvis = LVIS(self.annotation_file)
        self.image_ids = list(self.lvis.imgs.keys())
        self.categories = self.lvis.load_cats(self.lvis.get_cat_ids())
        self.classes = {cat['id']: cat['name'] for cat in self.categories}
        logger.info(f"Loaded {len(self.image_ids)} images and {len(self.classes)} categories.")

    def get_image(self, idx: int) -> np.ndarray:
        img_info = self.lvis.load_imgs([self.image_ids[idx]])[0]
        # LVIS images might be nested or direct depending on how they were downloaded
        img_path = os.path.join(self.root_dir, img_info['coco_url'].split('/')[-2], img_info['file_name'])
        if not os.path.exists(img_path):
             # Fallback
             img_path = os.path.join(self.root_dir, img_info['file_name'])
             
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_image_info(self, idx: int) -> Dict[str, Any]:
        return self.lvis.load_imgs([self.image_ids[idx]])[0]

    def get_ground_truth(self, idx: int) -> Dict[str, Any]:
        img_id = self.image_ids[idx]
        ann_ids = self.lvis.get_ann_ids(img_ids=[img_id])
        anns = self.lvis.load_anns(ann_ids)
        
        boxes = []
        labels = []
        for ann in anns:
            if 'bbox' in ann:
                boxes.append(ann['bbox'])
                labels.append(ann['category_id'])
                
        return {
            "image_id": img_id,
            "boxes": np.array(boxes),
            "labels": np.array(labels)
        }

    def evaluate(self, predictions: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        predictions format: list of dicts with 'image_id', 'category_id', 'bbox' (x, y, w, h), 'score'
        """
        logger.info("Evaluating predictions using lvis api...")
        lvis_results = self.lvis.load_res(predictions)
        lvis_eval = LVISEval(self.lvis, lvis_results, 'bbox')
        lvis_eval.run()
        lvis_eval.print_results()
        
        return {
            "mAP": float(lvis_eval.results['AP50-95']),
            "AP50": float(lvis_eval.results['AP50']),
            "AP75": float(lvis_eval.results['AP75']),
            "AP_r": float(lvis_eval.results['APr']), # Rare (novel proxies)
            "AP_c": float(lvis_eval.results['APc']), # Common
            "AP_f": float(lvis_eval.results['APf']), # Frequent
        }

    def __len__(self) -> int:
        return len(self.image_ids)
