from abc import ABC, abstractmethod
from typing import Dict, List, Any
import numpy as np

class BaseDataset(ABC):
    """
    Abstract Base Class for OSOD benchmarking datasets.
    """
    def __init__(self, root_dir: str, split: str, annotation_file: str):
        self.root_dir = root_dir
        self.split = split
        self.annotation_file = annotation_file
        self.classes = []
        self._load_annotations()

    @abstractmethod
    def _load_annotations(self):
        """Load dataset annotations into memory."""
        pass

    @abstractmethod
    def get_image(self, idx: int) -> np.ndarray:
        """Return image as a numpy array (RGB)."""
        pass

    @abstractmethod
    def get_ground_truth(self, idx: int) -> Dict[str, Any]:
        """Return ground truth bounding boxes, labels, and masks."""
        pass

    @abstractmethod
    def evaluate(self, predictions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Evaluate a list of predictions against the dataset ground truth."""
        pass

    def __len__(self) -> int:
        raise NotImplementedError
