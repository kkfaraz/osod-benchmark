# OSOD Benchmark: Beyond Closed-Set Detection

![OSOD Benchmark](https://img.shields.io/badge/Open--Set-Object_Detection-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C)
![License](https://img.shields.io/badge/License-MIT-green.svg)

This is the official, complete, end-to-end repository reproducing and extending the comparative analysis in the paper: **"Beyond Closed-Set Detection: A Comparative Study of Open-Set Object Detection Models for Known and Novel Objects"**.

This project unifies state-of-the-art closed-set detectors, open-vocabulary Vision-Language Models (VLMs), and Foundation Segmentation Models into a single, cohesive evaluation pipeline.

---

## 🚀 Features

- **Unified Interface:** One pipeline to evaluate `Mask R-CNN`, `DETR`, `Grounding DINO`, `SAM`, `Grounded-SAM`, `YOLO-World`, and `BLIP-2`.
- **Datasets:** Loaders for `COCO`, `LVIS`, `Pascal VOC`, and `Custom` datasets.
- **Automated Downloads:** Built-in scripts to securely fetch official checkpoints and datasets.
- **Robust Evaluation:** Computes mAP, AP50, latency, FPS, parameter count, and zero-shot open-vocabulary recall.
- **Publication-Ready Plots:** Automatically generates Bar charts, Radar charts, Heatmaps, and Bubble charts (Performance vs Efficiency).
- **Automated Reports:** Generates summary tables and reports in Markdown, LaTeX, CSV, and Excel.
- **Testing Suite:** Comprehensive Unit testing with Pytest.

---

## 🛠️ Repository Structure

```
osod-benchmark/
├── configs/           # YAML configs (models.yaml, default.yaml)
├── datasets/          # Standardized loaders (COCO, LVIS, VOC, Custom)
├── models/            # Universal wrappers (HuggingFace, Torchvision, Ultralytics)
├── scripts/           # Execution scripts (evaluate, visualize, download)
├── utils/             # Logging and profiling utilities
├── evaluation/        # Hardware metrics, failure analysis, ROC curves
├── visualization/     # Plotting logic for paper figures and images
├── tests/             # Unit and integration tests (pytest)
├── notebooks/         # Auto-generated Jupyter Notebooks
├── Dockerfile         # Containerized deployment
└── docker-compose.yml # GPU-enabled orchestration
```

---

## 💻 Installation (Local / Server)

Target OS: Ubuntu 22.04 | Target GPU: NVIDIA CUDA 11.8+

```bash
# 1. Clone the repository
git clone https://github.com/your-username/osod-benchmark.git
cd osod-benchmark

# 2. Create the environment
conda env create -f environment.yml
conda activate osod-benchmark

# 3. Install in editable mode
pip install -e .
```

---

## ☁️ Kaggle Deployment

To run this directly on Kaggle (P100 / T4 GPUs):

1. Open a new Kaggle Notebook.
2. Turn on **Internet** and **GPU** in the settings.
3. Run the setup script:
   ```bash
   !git clone https://github.com/your-username/osod-benchmark.git
   %cd osod-benchmark
   !bash scripts/kaggle_setup.sh
   ```
4. Run evaluation directly in the cell:
   ```bash
   !python -m scripts.evaluate --model "DETR" --dataset coco
   ```

---

## 🐳 Docker Deployment

To run this repository in an isolated Docker container with GPU passthrough:

```bash
docker-compose up --build
```

---

## 🏃 Quick Start

### 1. Download Weights & Data
```bash
python -m scripts.download_weights
python -m scripts.download_dataset --dataset coco2017_val
```

### 2. Run Evaluation
Evaluate `Grounding DINO` on the `COCO` dataset:
```bash
python -m scripts.evaluate --model "Grounding DINO" --dataset coco
```

### 3. Generate Visualizations
Generate all publication-quality figures from the evaluation data:
```bash
python -m scripts.generate_figures
```

### 4. Generate Reports
Compile the final CSVs into LaTeX, Markdown, and Excel reports:
```bash
python -m scripts.generate_report
```

### 5. Run Tests
Verify the installation:
```bash
pytest tests/
```

---

## 📜 Citation

If you use this benchmark suite in your research, please cite our paper:

```bibtex
@misc{osod_benchmark2026,
  title={Beyond Closed-Set Detection: A Comparative Study of Open-Set Object Detection Models for Known and Novel Objects},
  author={Faraz, Muhammad and Butt, Muhammad Haseeb and Abdullah, Muhammad and Manan, Abdul},
  year={2026},
  publisher={GitHub}
}
```

## ⚖️ License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
