import pytest
import numpy as np
import torch
from unittest.mock import patch, MagicMock

# We mock the model instantiation to avoid downloading huge weights during unit tests
@patch('models.mask_rcnn_wrapper.maskrcnn_resnet50_fpn')
def test_mask_rcnn_wrapper(mock_model):
    from models.mask_rcnn_wrapper import MaskRCNNWrapper
    
    config = {"name": "Mask R-CNN", "device": "cpu", "score_threshold": 0.5}
    wrapper = MaskRCNNWrapper(config)
    
    assert wrapper.model_name == "Mask R-CNN"
    assert wrapper.device.type == "cpu"
    
@patch('models.detr_wrapper.DetrForObjectDetection.from_pretrained')
@patch('models.detr_wrapper.DetrImageProcessor.from_pretrained')
def test_detr_wrapper(mock_processor, mock_model):
    from models.detr_wrapper import DETRWrapper
    
    config = {"name": "DETR", "device": "cpu", "model_id": "dummy"}
    wrapper = DETRWrapper(config)
    
    assert wrapper.model_name == "DETR"
    assert wrapper.device.type == "cpu"
    mock_model.assert_called_once_with("dummy")
