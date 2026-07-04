#!/bin/bash
# kaggle_setup.sh
# Automated script to configure a Kaggle Notebook environment for OSOD Benchmark

echo "Setting up Kaggle Environment for OSOD Benchmark..."

# 1. Update system dependencies
apt-get update && apt-get install -y libgl1-mesa-glx

# 2. Clone the repository (Assuming it's not already cloned)
# git clone https://github.com/your-username/osod-benchmark.git
# cd osod-benchmark

# 3. Install Python dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 4. Download weights to Kaggle working directory
mkdir -p /kaggle/working/checkpoints
ln -s /kaggle/working/checkpoints ./checkpoints
python -m scripts.download_weights

# 5. Link Kaggle input datasets to the data directory (if datasets were added via Kaggle UI)
# Assuming datasets are added in /kaggle/input/coco-2017-dataset
mkdir -p data
if [ -d "/kaggle/input/coco-2017-dataset" ]; then
    ln -s /kaggle/input/coco-2017-dataset ./data/coco
    echo "COCO dataset linked from Kaggle inputs."
else
    echo "Warning: COCO dataset not found in /kaggle/input/. You may need to download it."
fi

echo "Kaggle setup complete. You can now run: python -m scripts.evaluate --model DETR"
