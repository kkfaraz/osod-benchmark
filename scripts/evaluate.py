import argparse
import yaml
import torch
from pathlib import Path
from tqdm import tqdm

from utils.logger import logger
from datasets.coco_loader import COCODataset
from models.mask_rcnn_wrapper import MaskRCNNWrapper
from models.detr_wrapper import DETRWrapper
from models.grounding_dino_wrapper import GroundingDINOWrapper
from models.sam_wrapper import SAMWrapper
from models.grounded_sam_wrapper import GroundedSAMWrapper
from models.yolo_world_wrapper import YOLOWorldWrapper
from models.blip2_wrapper import BLIP2Wrapper

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def get_model(model_name: str, config: dict):
    model_config = config['models'].get(model_name)
    if not model_config:
        raise ValueError(f"Model {model_name} not found in config.")
        
    model_type = model_config.get('name')
    if model_type == "Mask R-CNN":
        return MaskRCNNWrapper(model_config)
    elif model_type == "DETR":
        return DETRWrapper(model_config)
    elif model_type == "Grounding DINO":
        return GroundingDINOWrapper(model_config)
    elif model_type == "Segment Anything Model":
        return SAMWrapper(model_config)
    elif model_type == "Grounded-SAM":
        return GroundedSAMWrapper(model_config)
    elif model_type == "YOLO-World":
        return YOLOWorldWrapper(model_config)
    elif model_type == "BLIP-2":
        return BLIP2Wrapper(model_config)
    else:
        raise NotImplementedError(f"Model wrapper for {model_type} is not yet implemented.")

def get_dataset(dataset_name: str, config: dict):
    ds_config = config['datasets'].get(dataset_name)
    if not ds_config:
        raise ValueError(f"Dataset {dataset_name} not found in config.")
        
    if ds_config['name'].startswith("coco"):
        return COCODataset(
            root_dir=ds_config['root'], 
            split=ds_config['split'], 
            annotation_file=ds_config['annotation_file']
        )
    else:
        raise NotImplementedError(f"Dataset loader for {dataset_name} is not yet implemented.")

def main():
    parser = argparse.ArgumentParser(description="OSOD Benchmark Evaluation Script")
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Path to base config')
    parser.add_argument('--models_config', type=str, default='configs/models.yaml', help='Path to models config')
    parser.add_argument('--model', type=str, required=True, help='Key of the model to evaluate (e.g., mask_rcnn, detr)')
    parser.add_argument('--dataset', type=str, default='coco', help='Key of the dataset to evaluate on')
    args = parser.parse_args()

    # Load configurations
    base_config = load_config(args.config)
    models_config = load_config(args.models_config)
    
    # Merge configs
    config = {**base_config, **models_config}
    
    logger.info(f"Starting evaluation of {args.model} on {args.dataset}")
    
    # Initialize Dataset
    dataset = get_dataset(args.dataset, config)
    
    # Initialize Model
    model = get_model(args.model, config)
    
    # Inference loop
    all_predictions = []
    
    logger.info(f"Running inference on {len(dataset)} images...")
    for idx in tqdm(range(len(dataset))):
        image = dataset.get_image(idx)
        img_info = dataset.get_image_info(idx)
        
        # Open-vocabulary prompt (categories of the dataset)
        # For closed-set models, this is ignored.
        prompt = list(dataset.classes.values())
        
        preds = model.predict(image, text_prompt=prompt)
        
        # Convert predictions to dataset format (e.g., COCO)
        boxes = preds['boxes']
        scores = preds['scores']
        labels = preds['labels']
        
        for i in range(len(boxes)):
            # Convert [xmin, ymin, xmax, ymax] to [xmin, ymin, width, height]
            x, y, x2, y2 = boxes[i]
            w = x2 - x
            h = y2 - y
            
            # Map model output label to dataset category ID if necessary
            # (assuming model outputs standard COCO IDs for this baseline)
            cat_id = int(labels[i])
            
            all_predictions.append({
                "image_id": img_info['id'],
                "category_id": cat_id,
                "bbox": [float(x), float(y), float(w), float(h)],
                "score": float(scores[i])
            })
            
    # Evaluation
    logger.info("Inference complete. Starting evaluation metrics computation...")
    metrics = dataset.evaluate(all_predictions)
    
    logger.info("=== Evaluation Results ===")
    for k, v in metrics.items():
        logger.info(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()
