import os
import urllib.request
from pathlib import Path
from utils.logger import logger

WEIGHTS = {
    "sam_vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
    "grounding_dino_tiny": "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
}

def download_file(url: str, dest_path: str):
    if os.path.exists(dest_path):
        logger.info(f"File already exists: {dest_path}")
        return
        
    logger.info(f"Downloading {url} to {dest_path}...")
    try:
        urllib.request.urlretrieve(url, dest_path)
        logger.info("Download complete.")
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")

def main():
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    
    for name, url in WEIGHTS.items():
        dest_path = checkpoint_dir / f"{name}.pth"
        download_file(url, str(dest_path))

if __name__ == "__main__":
    main()
