# G-Sample: Golden-Sample-Based Screaming Channel Attacks

This repository accompanies the paper **“G-Sample: Lightweight and Robust Far-Field EM Side-Channel Attacks via Single-Sample Analysis.”** It provides the G-Sample implementation, baseline implementations, pre-trained models, and links to the experimental datasets.

## 1. Overview

Far-field electromagnetic side-channel attacks (FEM-SCAs) pose practical threats to wireless systems by remotely extracting cryptographic information. Existing attacks commonly exploit leakage across trace segments, but noise and interference in practical environments can corrupt leakage patterns and degrade attack efficiency.

**Golden-Sample (G-Sample)** is a FEM-SCA scheme that employs a lightweight model to identify a single informative ("golden") sample per trace for the attack. The key insight is that a well-selected sample reduces temporal exposure to intermittent interference, potentially preserving informative leakage when the surrounding trace segment is corrupted.

G-Sample is evaluated against five baselines on the nRF52 DK Bluetooth implementation of AES at distances of 3, 6, 9, 12, and 15 m.

### Key Results

At 15 m under 25% interference, the reported reductions relative to the baseline comparisons in the paper are:

| Metric | Reduction |
| :--- | ---: |
| Traces required for key recovery | **53.5%** |
| Profiling data volume | **98.2%** |
| Training time | **57.1%** |
| Model storage  | **61.6%** |

These results are specific to the evaluated experimental conditions. Refer to the paper for the corresponding baseline comparisons and interference settings.

## 2. Experimental Datasets

The experiments use eight nRF52 DK boards (D1–D8), with disjoint profiling and attack devices.

### Dataset Overview

| Dataset | Devices | Acquisition conditions | Number of traces |
| :--- | :--- | :--- | ---: |
| Profiling | D1–D5 | Direct coaxial connection; 100 acquisitions averaged per trace | 200,000 |
| Attack (without interference) | D6–D8 | Single acquisition at 3, 6, 9, 12, and 15 m | 75,000 |

The profiling set contains 40,000 traces per device. The interference-free attack set contains 5,000 traces per device–distance combination. Refer to the paper for the interference settings and associated evaluation protocols.

### Dataset Download

[![Google Drive](https://img.shields.io/badge/Google%20Drive-Download_Datasets-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1RIh0pgiM814eScMAvm8hbUgf2rPJiGB2?usp=drive_link)

- `train_data/`: Profiling traces used for model training.
- `test_data/`: Attack traces used for experimental evaluation.
- **File format:** NumPy arrays (`.npy`).

The table above describes the experimental datasets reported in the paper. Consult the downloaded files for the available device, distance, and interference conditions.

## 3. Repository Structure

```text
.
├── Model/                  # Pre-trained model weights (.h5)
│   ├── GSample_1.h5         # Pre-trained G-Sample model (Mode 1)
│   ├── cnn_110.h5          # CNN model (110 samples)
│   ├── mlp_110.h5          # MLP model (110 samples)
│   └── ...                 # Other model weights
├── G-Sample.py             # G-Sample implementation
├── Baseline-CNN_110.py     # CNN baseline (110 samples)
├── Baseline-DAR-NN_110.py  # DAR-NN baseline (110 samples)
├── Baseline-MLP_110.py     # MLP baseline (110 samples)
├── Test.py                 # Evaluation of guessing entropy and success rate
├── image/                  # Sampling-mode illustrations
└── README.md               # Documentation
```

The listed files reflect the existing repository structure. Refer to the paper for the five baselines and experimental settings used in the reported results.

## 4. Operating Modes

G-Sample evaluates three sampling strategies: fixed (FIX), aggregated (AGG), and adaptive (ADA).

<div align="center">

<table>
<tr>

<!-- Card 1 -->
<td width="33%" valign="top">
<div align="center">
<img src="image/fix.png" width="95%" alt="Fixed sampling" />
  
### Fix mode
</div>
</td>

<!-- Card 2 -->
<td width="33%" valign="top">
<div align="center">
<img src="image/agg.png" width="95%" alt="Aggregated sampling" />
  
### AGG mode
</div>
</td>

<!-- Card 3 -->
<td width="33%" valign="top">
<div align="center">
<img src="image/ada.png" width="95%" alt="Adaptive sampling" />

### ADA mode
</div>
</td>

</tr>
</table>
</div>
