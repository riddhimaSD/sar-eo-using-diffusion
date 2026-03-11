# SAR-to-EO Image Translation

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Diffusers](https://img.shields.io/badge/Diffusers-0.27%2B-FFD21E)](https://huggingface.co/docs/diffusers)
[![License](https://img.shields.io/badge/License-MIT-22C55E)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Kaggle%20GPU-20BEFF?logo=kaggle)](https://kaggle.com)

**Project** — Conditional image synthesis from **Synthetic Aperture Radar (SAR)** to **Electro-Optical (EO)** satellite imagery using **Stable Diffusion v1.5** fine-tuned with a **ControlNet** conditioned on polarimetric SAR backscatter from the SpaceNet-6 dataset.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Getting Started](#getting-started)
- [Training](#training)
- [Inference](#inference)
- [Results](#results)
- [Evaluation Metrics](#evaluation-metrics)
- [System Design](#system-design)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

SAR satellites image the Earth in all-weather, day-and-night conditions by measuring microwave backscatter. The resulting images carry structural and physical information but are difficult to interpret visually. This project trains a **ControlNet** on top of Stable Diffusion v1.5 to synthesise photo-realistic optical images conditioned on SAR radar data.

**Key contributions:**

- **Physics-aware SAR preprocessing** — 3-channel encoding (mean intensity, cross-polarisation difference, log-ratio) derived from HH/HV/VH/VV polarimetric bands
- **Parameter-efficient fine-tuning** — only ControlNet is trained; VAE, UNet, and CLIP text encoder are frozen, reducing trainable parameters by ~95%
- **16 GB VRAM budget** — 8-bit AdamW, FP16 mixed precision, and gradient checkpointing allow training on a single Kaggle P100
- **Standardised evaluation** — PSNR, SSIM, LPIPS, FID, and SCC computed on centre-cropped tiles to exclude no-data border padding

---

## Architecture

```
SAR Image (HH / HV / VH / VV bands)
          |
          v
  Physics-Aware Preprocessing
  +----------------------------+
  | Ch1: Mean Intensity        |
  | Ch2: |HH - VV|            |
  | Ch3: log(1 + VV/(VH+e))   |
  +----------------------------+
          |  SAR condition [0, 1]
          v
  +------------------+
  |   ControlNet     |  <-- Fine-tuned (FP32, trainable)
  |  (soft-edge init)|      lllyasviel/control_v11p_sd15_softedge
  +------------------+
          |  residuals
          v
  +------------------+      +---------------------+
  |  UNet (frozen)   | <--- |  CLIP Text Encoder  |
  |  FP16, SD v1.5   |      |  (frozen, FP16)     |
  +------------------+      +---------------------+
          |
          v
  +------------------+
  |  VAE Decoder     |  <-- AutoencoderKL (frozen, FP16)
  +------------------+
          |
          v
  Generated EO Image (512x512 RGB)
```

See [SYSTEM_DESIGN.md](./SYSTEM_DESIGN.md) for the complete architecture and design decision documentation.

---

## Project Structure

```
SAR-to-EO/Diffusion/
|
+-- configs/
|   +-- config.py                  # Central configuration — all hyperparameters and paths
|
+-- src/
|   +-- preprocessing.py           # Lee filter and physics-aware SAR channel engineering
|   +-- dataset.py                 # SpaceNetSAR2EO Dataset and DataLoader factory
|   +-- models.py                  # Model loading, freezing, and optimiser helpers
|   +-- train.py                   # ControlNet training loop (Accelerate)
|   +-- inference.py               # Batch SAR-to-EO generation and triplet visualisation
|   +-- evaluate.py                # PSNR / SSIM / LPIPS / FID / SCC evaluation
|
+-- scripts/
|   +-- run_train.py               # CLI entry point: python scripts/run_train.py [--args]
|   +-- run_inference.py           # CLI entry point: python scripts/run_inference.py [--args]
|
+-- results/                       # Sample inference output images
+-- project-final (1).ipynb  # Original Kaggle notebook (reference)
+-- requirements.txt
+-- setup.sh
+-- SYSTEM_DESIGN.md
+-- README.md
```

---

## Tech Stack

| Category              | Tools / Libraries                                           |
|-----------------------|-------------------------------------------------------------|
| Language              | Python 3.11                                                 |
| Deep Learning         | PyTorch 2.1+, Hugging Face Diffusers                        |
| Diffusion Backbone    | Stable Diffusion v1.5 (RunwayML)                            |
| Conditioning          | ControlNet (`control_v11p_sd15_softedge`)                   |
| Memory Efficiency     | `bitsandbytes` 8-bit AdamW, gradient checkpointing, FP16   |
| Training Infrastructure | Hugging Face Accelerate (mixed precision + gradient accumulation) |
| SAR / Geospatial      | `rasterio`, `scipy` (Lee speckle filter)                    |
| Evaluation            | `torchmetrics` (PSNR, SSIM, LPIPS, FID, SCC)              |
| Platform              | Kaggle (P100 GPU, 16 GB VRAM)                               |

---

## Dataset

| Property     | Details                                                                 |
|--------------|-------------------------------------------------------------------------|
| Name         | SpaceNet-6 (AOI_11_Rotterdam)                                           |
| Source       | [SpaceNet on AWS / Kaggle](https://spacenet.ai/sn6-challenge/)         |
| SAR Bands    | 4-band polarimetric GeoTIFF: HH, HV, VH, VV (Capella Space X-band)    |
| Optical      | 3-band PS-RGB GeoTIFF (PlanetScope)                                     |
| Tile Size    | 512 x 512 px                                                            |
| Paired Tiles | ~3,401                                                                  |

> The dataset is not included in this repository. Download it from the Kaggle competition page and set the path in `configs/config.py` under `data_root`.

**SAR 3-Channel Encoding**

| Channel | Formula                   | Physical Interpretation               |
|---------|---------------------------|---------------------------------------|
| Ch 1    | `mean(HH, HV, VH, VV)`   | Total backscatter power               |
| Ch 2    | `abs(HH - VV)`            | Double-bounce scattering (buildings)  |
| Ch 3    | `log(1 + VV / (VH + e))` | Volume scattering (vegetation, soil)  |

---

## Getting Started

### Prerequisites

- Python 3.9 or higher
- CUDA-capable GPU with 16 GB VRAM (or Kaggle free GPU tier)
- Linux, macOS, or WSL2

### One-Command Setup (Kaggle)

```bash
bash setup.sh
```

### Manual Setup (Local)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/SAR-to-EO-Diffusion.git
cd SAR-to-EO-Diffusion

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Edit paths
#    Open configs/config.py and set data_root and model_id
```

---

## Training

All hyperparameters are centralised in [`configs/config.py`](./configs/config.py).

```bash
# Run with default config (Kaggle paths)
python scripts/run_train.py

# Override specific parameters
python scripts/run_train.py \
    --data_root /path/to/AOI_11_Rotterdam \
    --model_id  /path/to/sd-v1-5 \
    --num_epochs 20 \
    --learning_rate 1e-8

# Display all options
python scripts/run_train.py --help
```

**Training configuration:**

| Parameter                  | Value  | Notes                                       |
|----------------------------|--------|---------------------------------------------|
| Learning rate              | 1e-8   | Low — SD backbone already well-converged    |
| Effective batch size       | 8      | 1 sample x 8 gradient accumulation steps    |
| Epochs                     | 20     | Resumable from checkpoint                   |
| Mixed precision            | FP16   | ControlNet activations and backward pass    |
| Trainable parameters       | ControlNet only | VAE, UNet, CLIP are frozen         |
| Optimiser                  | AdamW8bit | ~4x lower VRAM vs FP32 Adam            |
| Attention optimisation     | Gradient checkpointing | Trades compute for VRAM      |

---

## Inference

```bash
# Generate 32 output triplets (SAR input | Generated EO | Ground Truth EO)
python scripts/run_inference.py

# Custom settings
python scripts/run_inference.py \
    --checkpoint /path/to/output_model/checkpoint \
    --num_images 16 \
    --guidance_scale 7.5 \
    --num_steps 20

# Display all options
python scripts/run_inference.py --help
```

Each output is saved as a PNG containing three panels: the input SAR image, the generated optical image, and the ground-truth optical image for visual comparison.

---

## Results

The model generates 512x512 optical satellite imagery conditioned on SAR radar input. The following sample shows a representative output from the Rotterdam port area (SpaceNet-6, AOI_11).

**Sample Output — SAR Input | Generated EO | Ground Truth EO**

![Sample inference output showing SAR input, generated EO, and ground truth EO for Rotterdam port area](results/Screenshot%202026-03-12%20003446.png)

| Panel | Description |
|-------|-------------|
| Left  | Input SAR image (3-channel physics-aware encoding, [0, 1]) |
| Centre | Generated EO image — synthesised by ControlNet-guided diffusion |
| Right | Ground truth PS-RGB optical image from PlanetScope |

**Quantitative Results**

| Metric | Value |
|--------|-------|
| PSNR   | —     |
| SSIM   | —     |
| LPIPS  | —     |
| FID    | —     |
| SCC    | —     |

> Results table to be populated after a full 20-epoch training run.

---

## Evaluation Metrics

| Metric | Description                                   | Direction        |
|--------|-----------------------------------------------|------------------|
| PSNR   | Peak Signal-to-Noise Ratio (pixel fidelity)   | Higher is better |
| SSIM   | Structural Similarity Index                   | Higher is better |
| LPIPS  | Learned Perceptual Image Patch Similarity (VGG) | Lower is better |
| FID    | Frechet Inception Distance (distributional realism, feature=2048) | Lower is better |
| SCC    | Spatial Correlation Coefficient (Laplacian edge correlation) | Higher is better |

All metrics are computed on centre-cropped 400x400 regions to exclude no-data padding at tile borders.

---

## System Design

See [SYSTEM_DESIGN.md](./SYSTEM_DESIGN.md) for the complete technical documentation, including:

- Detailed architecture diagrams
- VRAM budget breakdown per component
- Key design decisions (ControlNet vs LoRA, soft-edge init, FP16 strategy)
- SAR preprocessing rationale
- Evaluation protocol and metric implementation details
- Known limitations and future work

---

## Roadmap

- [x] Physics-aware SAR preprocessing (3-channel encoding)
- [x] SpaceNet-6 paired dataset loader with reproducible geometric transforms
- [x] ControlNet fine-tuning pipeline (Accelerate, 8-bit AdamW, FP16)
- [x] Checkpoint resume support
- [x] Batch inference with Classifier-Free Guidance
- [x] Standardised evaluation (PSNR / SSIM / LPIPS / FID / SCC)
- [x] Modular Python package (`src/`, `configs/`, `scripts/`)
- [ ] Full 20-epoch training run and quantitative results
- [ ] Comparison with pix2pix and CycleGAN baselines
- [ ] Multi-city generalisation (AOI_2 Las Vegas, AOI_18 Jacksonville)
- [ ] Inference API (FastAPI)

---

## License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  Remote Sensing &nbsp;|&nbsp; Generative AI &nbsp;|&nbsp; Computer Vision
</p>
