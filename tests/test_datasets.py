import pytest
import numpy as np
from datasets.custom_dataset import CustomDataset

def test_custom_dataset_initialization(tmp_path):
    # Create a dummy image directory
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    
    # Create a dummy image
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    import cv2
    cv2.imwrite(str(img_dir / "test.jpg"), dummy_img)
    
    dataset = CustomDataset(root_dir=str(img_dir))
    
    assert len(dataset) == 1
    assert dataset.get_image_info(0)["file_name"] == "test.jpg"
    
def test_dataset_ground_truth(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    
    dataset = CustomDataset(root_dir=str(img_dir))
    gt = dataset.get_ground_truth(0)
    
    assert "boxes" in gt
    assert "labels" in gt
    assert len(gt["boxes"]) == 0
