import nbformat as nbf
import os
from pathlib import Path
from utils.logger import logger

def create_inference_demo(out_path: Path):
    nb = nbf.v4.new_notebook()
    
    text_intro = """# OSOD Benchmark: Inference Demo
This notebook demonstrates how to load a model and run zero-shot inference on custom images."""
    
    code_imports = """import cv2
import matplotlib.pyplot as plt
from configs.default import load_config
from models.grounding_dino_wrapper import GroundingDINOWrapper
from visualization.image_utils import draw_boxes_and_masks

# Load image
img = cv2.imread('data/custom/test.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img)
plt.axis('off')
plt.show()"""

    code_infer = """# Initialize Model
config = {"model_id": "IDEA-Research/grounding-dino-tiny", "device": "cuda", "box_threshold": 0.3, "text_threshold": 0.25}
model = GroundingDINOWrapper(config)

# Run Inference
prompt = "dog. person. car."
predictions = model.predict(img, text_prompt=prompt)

# Visualize
annotated_img = draw_boxes_and_masks(img, predictions)
plt.figure(figsize=(10, 10))
plt.imshow(annotated_img)
plt.axis('off')
plt.show()"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(text_intro),
        nbf.v4.new_code_cell(code_imports),
        nbf.v4.new_code_cell(code_infer)
    ]
    
    with open(out_path, 'w') as f:
        nbf.write(nb, f)

def main():
    try:
        import nbformat
    except ImportError:
        logger.error("nbformat is not installed. Run: pip install nbformat")
        return
        
    out_dir = Path("notebooks")
    out_dir.mkdir(exist_ok=True)
    
    logger.info("Generating Jupyter Notebooks...")
    create_inference_demo(out_dir / "inference_demo.ipynb")
    logger.info(f"Notebooks saved to {out_dir.absolute()}")

if __name__ == "__main__":
    main()
