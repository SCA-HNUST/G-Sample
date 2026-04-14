# G-Sample: Golden-Sample based Screaming Channel Attack

This repository contains the official implementation of the paper **"G-Sample: An Ultra-Lightweight Screaming Channel Attack Framework with Resilience to Trace Attenuation"**.

## 1. Overview
Screaming Channel Attacks (i.e., far-field EM side-channel attacks) pose a realistic threat to IoT edge devices. However, in real-world remote scenarios, captured traces are often severely degraded by RF interference, noise, and multipath fading.

To combat this, we propose **G-Sample** (Golden-Sample), a novel attack framework that leverages **a single specific time sample point** per cryptographic operation instead of full trace fragments. Driven by ultra-lightweight neural networks, G-Sample significantly reduces profiling overhead and storage requirements while achieving state-of-the-art (SOTA) attack efficiency.

### Key Performance vs. Baselines:
- **-53.5%** Traces required for key recovery under the trace attenuation scenario.
- **-94.7%** Profiling data required.
- **-57.0%** Training time.
- **-61.6%** Model storage size.

## 2.Experimental Dataset

Due to the significant size of side-channel traces, the datasets are hosted on an anonymous cloud storage. Both training and testing data are provided in a single unified link.

### Download Link
*   **Full Dataset Link:**[![Google Drive](https://img.shields.io/badge/Google%20Drive-Download_Datasets-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1RIh0pgiM814eScMAvm8hbUgf2rPJiGB2?usp=drive_link)
*   **Contents:** The shared folder contains:
    *   `train_data/`: Profiling traces used for model training.
    *   `test_data/`: Attack traces used for evaluation.
*   **Format:** Files are stored as `.npy`.
*   **Total Size:** ~ 730 MB
---

## 3. Repository Structure
```text
.
├── Model/                  # Pre-trained ultra-lightweight models (.h5)
│   ├── GSample_1.h5        # Pre-trained G-Sample model (Mode 1)
│   ├── cnn_110.h5          # Baseline CNN model (110 samples)
│   ├── mlp_110.h5          # Baseline MLP model (110 samples)
│   └── ...                 # Other baseline model weights
├── G-Sample.py             # Main framework for G-Sample attack
├── Baseline-CNN_110.py     # Baseline attack using CNN (110 samples)
├── Baseline-CNN_400.py     # Baseline attack using CNN (400 samples)
├── Baseline-DAR-NN_110.py  # Baseline attack using DAR-NN (110 samples)
├── Baseline-MLP_110.py     # Baseline attack using MLP (110 samples)
├── Test.py                 # Evaluation script for testing GE and SR
└── README.md               # Documentation
```


## 4.Operating Modes

<div align="center">

<table>
<tr>

<!-- Card 1 -->
<td width="33%" valign="top">
<div align="center">
<img src="image\fix.png" width="95%" />
  
### Fix mode 
</div>
</td>

<!-- Card 2 -->
<td width="33%" valign="top">
<div align="center">
<img src="image\agg.png" width="95%" />
  
### AGG mode  
</div>
</td>

<!-- Card 3 -->
<td width="33%" valign="top">
<div align="center">
<img src="image\ada.png" width="95%" />

### ADA mode  
</div>
</td>

</tr>
</table>
</div>

