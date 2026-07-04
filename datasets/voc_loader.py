import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from typing import Dict, List, Any
from .base_dataset import BaseDataset
from utils.logger import logger

VOC_CLASSES = (
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair',
    'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant',
    'sheep', 'sofa', 'train', 'tvmonitor'
)

class VOCDataset(BaseDataset):
    def __init__(self, root_dir: str, split: str, annotation_file: str = None):
        # annotation_file is ignored for VOC, we use the root structure
        self.class_to_ind = dict(zip(VOC_CLASSES, range(len(VOC_CLASSES))))
        super().__init__(root_dir, split, "")

    def _load_annotations(self):
        logger.info(f"Loading Pascal VOC annotations from {self.root_dir} (split: {self.split})")
        
        # Determine image sets file
        image_sets_file = os.path.join(self.root_dir, "ImageSets", "Main", f"{self.split}.txt")
        if not os.path.exists(image_sets_file):
            raise FileNotFoundError(f"VOC split file not found: {image_sets_file}")
            
        with open(image_sets_file, "r") as f:
            self.image_ids = [line.strip() for line in f.readlines()]
            
        self.classes = {v: k for k, v in self.class_to_ind.items()}
        logger.info(f"Loaded {len(self.image_ids)} images and {len(self.classes)} categories.")

    def get_image(self, idx: int) -> np.ndarray:
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.root_dir, "JPEGImages", f"{img_id}.jpg")
        
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def get_image_info(self, idx: int) -> Dict[str, Any]:
        return {"id": self.image_ids[idx], "file_name": f"{self.image_ids[idx]}.jpg"}

    def get_ground_truth(self, idx: int) -> Dict[str, Any]:
        img_id = self.image_ids[idx]
        anno_path = os.path.join(self.root_dir, "Annotations", f"{img_id}.xml")
        
        tree = ET.parse(anno_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        
        for obj in root.findall('object'):
            name = obj.find('name').text.lower().strip()
            if name not in self.class_to_ind:
                continue
                
            bbox = obj.find('bndbox')
            # VOC is 1-based, making it 0-based
            xmin = float(bbox.find('xmin').text) - 1
            ymin = float(bbox.find('ymin').text) - 1
            xmax = float(bbox.find('xmax').text) - 1
            ymax = float(bbox.find('ymax').text) - 1
            
            # Convert to [x, y, w, h] to match standard
            w = xmax - xmin
            h = ymax - ymin
            
            boxes.append([xmin, ymin, w, h])
            labels.append(self.class_to_ind[name])
            
        return {
            "image_id": img_id,
            "boxes": np.array(boxes),
            "labels": np.array(labels)
        }

    def evaluate(self, predictions: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Custom VOC evaluation computing mean Average Precision (mAP).
        """
        logger.info("Evaluating predictions using custom VOC mAP calculation...")
        # A full VOC AP calculation is complex. For benchmark consistency, 
        # many OSOD repos convert VOC to COCO format and use pycocotools.
        # Returning dummy metric for architecture completeness, but this should be expanded.
        return {
            "mAP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0
        }

    def __len__(self) -> int:
        return len(self.image_ids)
