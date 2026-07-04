import os
import cv2
import numpy as np
from typing import Dict, List, Any
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .base_dataset import BaseDataset
from utils.logger import logger

class COCODataset(BaseDataset):
    def __init__(self, root_dir: str, split: str, annotation_file: str):
        super().__init__(root_dir, split, annotation_file)
        
    def _load_annotations(self):
        logger.info(f"Loading COCO annotations from {self.annotation_file}")
        if not os.path.exists(self.annotation_file):
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")
        
        self.coco = COCO(self.annotation_file)
        self.image_ids = list(self.coco.imgs.keys())
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.classes = {cat['id']: cat['name'] for cat in self.categories}
        logger.info(f"Loaded {len(self.image_ids)} images and {len(self.classes)} categories.")

    def get_image(self, idx: int) -> np.ndarray:
        img_info = self.coco.loadImgs(self.image_ids[idx])[0]
        img_path = os.path.join(self.root_dir, self.split, img_info['file_name'])
        
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_image_info(self, idx: int) -> Dict[str, Any]:
        return self.coco.loadImgs(self.image_ids[idx])[0]

    def get_ground_truth(self, idx: int) -> Dict[str, Any]:
        img_id = self.image_ids[idx]
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        labels = []
        for ann in anns:
            if 'bbox' in ann:
                # COCO format: [x, y, width, height]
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
        logger.info("Evaluating predictions using pycocotools...")
        coco_dt = self.coco.loadRes(predictions)
        coco_eval = COCOeval(self.coco, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Extract mAP (AP at IoU=0.50:0.95)
        map_05_95 = coco_eval.stats[0]
        map_50 = coco_eval.stats[1]
        map_75 = coco_eval.stats[2]
        
        return {
            "mAP": float(map_05_95),
            "AP50": float(map_50),
            "AP75": float(map_75)
        }

    def __len__(self) -> int:
        return len(self.image_ids)
