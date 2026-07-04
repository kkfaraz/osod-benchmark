import os
import argparse
import urllib.request
import tarfile
import zipfile
from pathlib import Path
from utils.logger import logger

DATASETS = {
    "coco2017_val": {
        "images": "http://images.cocodataset.org/zips/val2017.zip",
        "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    },
    "lvis_v1_val": {
        "annotations": "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
    },
    "voc2012": {
        "data": "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
    }
}

def extract_file(filepath: str, extract_dir: str):
    logger.info(f"Extracting {filepath} to {extract_dir}...")
    if filepath.endswith('.zip'):
        with zipfile.ZipFile(filepath, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    elif filepath.endswith('.tar') or filepath.endswith('.tar.gz'):
        with tarfile.open(filepath, 'r:*') as tar_ref:
            tar_ref.extractall(extract_dir)
    else:
        logger.warning(f"Unsupported archive format: {filepath}")

def download_and_extract(url: str, download_dir: Path):
    filename = url.split('/')[-1]
    filepath = download_dir / filename
    
    if not filepath.exists():
        logger.info(f"Downloading {url}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            logger.info("Download complete.")
        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            return
            
    extract_file(str(filepath), str(download_dir))
    logger.info("Extraction complete.")

def main():
    parser = argparse.ArgumentParser(description="Download datasets for OSOD Benchmark")
    parser.add_argument('--dataset', type=str, required=True, choices=DATASETS.keys(), help='Dataset to download')
    args = parser.parse_args()

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    dataset_info = DATASETS[args.dataset]
    dataset_dir = data_dir / args.dataset.split('_')[0]
    dataset_dir.mkdir(exist_ok=True)
    
    for key, url in dataset_info.items():
        download_and_extract(url, dataset_dir)

if __name__ == "__main__":
    main()
