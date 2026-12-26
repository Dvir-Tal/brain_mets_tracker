# Brain Metastasis 3D Longitudinal Tracker & Growth Forecasting

An end-to-end 3D medical imaging pipeline for **brain metastasis segmentation, patient-specific 3D brain reconstruction, longitudinal lesion tracking, and volumetric growth forecasting**, built on the BraTS-MET dataset.

## Key Features
- **3D Segmentation (`HybridSegResNet3D`, 14.69M params):** Multi-channel 3D MRI segmentation (Whole Tumor, Tumor Core, Enhancing Tumor) trained with Dice + Focal loss and mixed precision (AMP FP16).
- **Patient-Specific 1:1 3D Reconstruction:** Extracts translucent glass-brain and metastasis surface meshes directly from each patient's MRI coordinates via Marching Cubes (`src/04_brain3d_tracker.py`).
- **Longitudinal Tracking & Clinical Classification:** Matches individual metastases across scans using Hungarian assignment (spatial IoU + centroid distance), computes Volume Doubling Time (VDT), and classifies lesion status (**Baseline / Growing / Stable / Shrinking / New**).
- **Gradual Growth Forecasting:** Fits a weighted damped log-linear volumetric model per lesion and synthesizes multi-step 3D forecast boundary shells (`+15d` to `+60d`) with 95% uncertainty bands.
- **Interactive Dashboard & Portable Reports (`src/05_app_dashboard.py`):** Streamlit + Plotly WebGL interface featuring locked-camera timeline scrubbing, simultaneous translucent **Previous-Scan Ghost Overlay**, orthogonal 2D T1c MRI slice inspection with **Jump-to-Lesion**, Ground Truth vs. Prediction comparison, and one-click standalone HTML/CSV export.

## Baseline Training Results (40 Epochs, Tesla T4)
Trained on BraTS-MET (140 train / 30 validation volumes):

| Metric | Epoch 1 | Epoch 20 | Epoch 40 (Best) |
| :--- | :---: | :---: | :---: |
| **WT Dice** | 0.4751 | 0.5766 | **0.6605** |
| **TC Dice** | 0.1458 | 0.5342 | **0.6342** |
| **ET Dice** | 0.0003 | 0.4752 | **0.5815** |
| **Mean Dice** | 0.2071 | 0.5287 | **0.6254** |
| **Lesion Recall** | 30.9% | 39.0% | **55.2%** |
| **Lesion Precision** | 33.1% | 76.8% | **84.3%** |

![Training Curves](assets/training_curves.png)

## Quick Start

### 1. Install Dependencies
```bash
pip install numpy scipy pandas scikit-image plotly streamlit