# System Design — SAR-to-EO Image Translation

> **Project:** SAR-to-EO Image Translation Project
> **Document Version:** 2.0
> **Last Updated:** March 2026
> **Status:** Living Document

---

## Table of Contents

1. [Project Goals](#1-project-goals)
2. [High-Level Architecture](#2-high-level-architecture)
3. [SAR Preprocessing Design](#3-sar-preprocessing-design)
4. [Model Architecture](#4-model-architecture)
5. [Training Pipeline](#5-training-pipeline)
6. [Inference Pipeline](#6-inference-pipeline)
7. [Evaluation Protocol](#7-evaluation-protocol)
8. [Memory Optimisation Strategy](#8-memory-optimisation-strategy)
9. [Directory & Code Design](#9-directory--code-design)
10. [Configuration Management](#10-configuration-management)
11. [Key Design Decisions](#11-key-design-decisions)
12. [Known Limitations & Future Work](#12-known-limitations--future-work)

---

## 1. Project Goals

### Primary Goal
Translate **Synthetic Aperture Radar (SAR)** satellite imagery into **Electro-Optical (EO)**
imagery using a generative diffusion model, conditioned on radar backscatter physics.

### Success Criteria

| Metric          | Target     | Notes                                      |
|-----------------|------------|--------------------------------------------|
| PSNR            | ≥ 22 dB    | Pixel-level fidelity (after centre crop)   |
| SSIM            | ≥ 0.75     | Structural similarity                      |
| LPIPS (VGG)     | ≤ 0.30     | Perceptual quality                         |
| FID             | ≤ 50       | Distribution realism (feature=2048)        |
| SCC             | ≥ 0.70     | Spatial edge correlation                   |
| Training VRAM   | ≤ 16 GB    | Fits Kaggle P100 free tier                 |

### Non-Goals (v1)
- Real-time inference (< 1 s per image is not needed — 20-step generation is ~8 s on P100)
- SAR target detection or segmentation (pure image-to-image translation only)
- Video or time-series processing

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                     SAR-to-EO DIFFUSION PIPELINE                      │
└──────────────────────────────────────────────────────────────────────┘

   SAR GeoTIFF                    EO GeoTIFF (Ground Truth)
  (4 bands: HH/HV/VH/VV)         (3 bands: R/G/B)
         │                                │
         ▼                                ▼
  ┌─────────────────┐           ┌─────────────────┐
  │  Preprocessing  │           │  VAE Encoder    │
  │  (Lee + 3-ch)   │           │  → Latent z     │
  └─────────────────┘           └─────────────────┘
         │ SAR condition [0,1]           │ latents × 0.18215
         │                              │
         ▼                              ▼
  ┌─────────────────┐           ┌─────────────────┐
  │  ControlNet     │──residuals▶│    UNet         │
  │  (trainable)    │           │    (frozen)      │
  └─────────────────┘           └─────────────────┘
                                         │ noise pred
                                         ▼
                                 MSE Loss vs. true noise
                                         │
                                  backward() / step()
                                         │
                                  ControlNet weights
                                  updated ────────▶ checkpoint
```

---

## 3. SAR Preprocessing Design

### Why 3-Channel Encoding?

Raw SpaceNet-6 SAR has 4 bands (HH, HV, VH, VV). Naively concatenating all 4 wastes model
capacity on correlated channels. We instead derive 3 **physics-meaningful** channels:

| Channel | Formula                    | Physical Meaning                          |
|---------|----------------------------|-------------------------------------------|
| **Ch 1** | `(HH+HV+VH+VV) / 4`      | Total backscatter power (overall scene)   |
| **Ch 2** | `\|HH − VV\|`              | Double-bounce scattering (buildings)      |
| **Ch 3** | `log(1 + VV / (VH + ε))`  | Volume/diffuse scattering (vegetation)    |

Each channel is independently min-max normalised to `[0, 1]`.

### Why These Channels?

```
HH alone: road/water (low backscatter)  ─┐
VV alone: surface roughness             ─┤─ hard to interpret visually
HV/VH:   volume scattering             ─┘

Ch1: Overall brightness proxy → good for VAE feature init
Ch2: Urban structure edges → aligns with ControlNet edge priors
Ch3: Vegetation/moisture proxy → colour channel differentiation
```

### Lee Filter (Optional)

The `lee_filter_fast()` function reduces multiplicative speckle noise using a
uniform_filter-based approximation. Disabled by default (adds latency without
consistent PSNR improvement for diffusion models).

---

## 4. Model Architecture

### Base: Stable Diffusion v1.5

| Component       | Role                                    | Precision | Trainable |
|-----------------|-----------------------------------------|-----------|-----------|
| **VAE**         | Encode EO → latents; Decode → EO        | FP16      | ❌ Frozen |
| **CLIP Encoder**| Encode text prompt → embeddings         | FP16      | ❌ Frozen |
| **UNet**        | Denoise latents, conditioned by CLIP    | FP16      | ❌ Frozen |
| **ControlNet**  | Inject SAR conditioning into UNet        | FP32      | ✅ Trained |

### ControlNet Initialisation

We initialise from `lllyasviel/control_v11p_sd15_softedge` (soft-edge detector pre-training)
rather than random init, because:
- SAR imagery resembles edge maps (high-contrast structural boundaries)
- Soft-edge weights already encode spatial structural priors
- Faster convergence vs. Canny-edge or random init

### Text Prompt Strategy

```
Positive: "Orthorectified optical satellite imagery, top-down nadir view,
           remote sensing, photorealistic, 8k uhd, highly detailed texture"

Negative: "cartoon, painting, illustration, video game, 3d render, cgi,
           unnatural shadows, high contrast, oversaturated, noise, artifacts,
           low quality, blurry"
```

Using a descriptive scientific prompt forces the UNet's CLIP-conditioned prior
toward photorealistic top-down imagery rather than artworks or oblique views.

---

## 5. Training Pipeline

```
DataLoader (batch_size=1, num_workers=2)
       │
       ▼
batch = { pixel_values: EO [-1,1], conditioning_pixel_values: SAR [0,1] }
       │
       ├─── VAE.encode(EO) → latents × 0.18215
       │
       ├─── Sample timestep t ~ Uniform[0, 1000)
       │
       ├─── Add DDPM noise → noisy_latents
       │
       ├─── CLIP text encode(prompt) → encoder_hidden_states
       │
       ├─── ControlNet(noisy_latents, t, SAR) → residuals
       │
       ├─── UNet(noisy_latents, t, CLIP, residuals) → noise_pred
       │
       └─── MSE(noise_pred, true_noise) → loss → backward
```

### Key Hyperparameters

| Parameter                   | Value   | Rationale                                   |
|-----------------------------|---------|---------------------------------------------|
| Learning rate               | 1e-8    | Very low — SD weights already well-trained  |
| Train batch size            | 1       | VRAM constraint (16 GB P100)                |
| Gradient accumulation       | 8       | Effective batch = 8                         |
| Epochs                      | 20      | Limited Kaggle GPU hours                    |
| Mixed precision             | FP16    | ~2× throughput, halves VRAM                 |
| Optimiser                   | AdamW8bit | 4× less VRAM than FP32 Adam              |
| LR schedule                 | Constant| No decay for short fine-tune                |
| Gradient checkpointing      | Yes     | Trades compute for VRAM on ControlNet       |

---

## 6. Inference Pipeline

```
Random SAR tile from dataset
          │
          ▼
   TextEmbed(prompt) ─────────────────────────────────────────┐
                                                              │
   Initial latents ~ N(0,I) (shape: [1, 4, 64, 64])         │
          │                                                   │
          ▼                                                   │
   ┌──── UniPCMultistepScheduler (20 steps) ────────────┐    │
   │                                                    │    │
   │  for t in timesteps:                               │    │
   │    latent_input = cat([latents]*2)    # CFG trick  │    │
   │    sar_input    = cat([SAR]*2)                     │    │
   │                                                    │    │
   │    residuals = ControlNet(latent_input, t, SAR)    │    │
   │    noise_pred = UNet(latent_input, t, ◄───────────────┘
   │                      CLIP_embed, residuals)        │
   │    # Classifier-Free Guidance:                     │
   │    noise = uncond + 7.5 × (cond − uncond)          │
   │    latents = scheduler.step(noise, t, latents)     │
   │                                                    │
   └────────────────────────────────────────────────────┘
          │
          ▼
   VAE.decode(latents / 0.18215) → EO image (512×512)
          │
          ▼
   Save PNG: [SAR | Generated | Ground Truth]
```

**Guidance Scale = 7.5** — Standard SD inference setting; higher = more
prompt adherent but less spatial accuracy.

---

## 7. Evaluation Protocol

### Metrics

| Metric | Implementation         | Notes                                     |
|--------|------------------------|-------------------------------------------|
| **PSNR** | `torchmetrics.PeakSignalNoiseRatio` | data_range=1.0 |
| **SSIM** | `torchmetrics.StructuralSimilarityIndexMeasure` | data_range=1.0 |
| **LPIPS**| `torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity` | VGG, normalize=True |
| **FID** | `torchmetrics.FrechetInceptionDistance` | feature=2048 (InceptionV3 pool3) |
| **SCC** | Custom (Laplacian correlation) | Spatial structural alignment |

### Pre-processing for Evaluation

1. Un-normalise model output: `(tensor × 0.5 + 0.5).clamp(0, 1)` → `[0, 1]`
2. **Centre-crop to 400×400** — removes grey-padded tile borders (no-data region at SpaceNet-6 tile edges)
3. FID: convert to uint8 `[0, 255]`

### SCC (Spatial Correlation Coefficient)

Custom metric based on edge-map correlation via a Laplacian high-pass filter:

```python
kernel = [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]   # Laplacian
SCC = Pearson_corr(Laplacian(pred), Laplacian(target))
```

Measures how well the generated image matches the structural/edge layout
of the ground-truth optical image — more meaningful than raw pixel PSNR.

---

## 8. Memory Optimisation Strategy

**Target:** Fit training on a single 16 GB P100 GPU.

| Technique                        | VRAM Saved | Applied To         |
|----------------------------------|------------|--------------------|
| Freeze VAE + UNet + CLIP (FP16)  | ~10 GB     | Backbone models    |
| 8-bit AdamW (`bitsandbytes`)     | ~3 GB      | Optimiser states   |
| Gradient checkpointing           | ~2 GB      | ControlNet forward |
| Gradient accumulation (×8)       | 0 GB       | Effective BS setup |
| Mixed precision training (FP16)  | ~2 GB      | ControlNet         |
| `torch.cuda.empty_cache()` pre-run | ~0.5 GB | Leftover cache     |

**Estimated VRAM Usage at Training:**
```
Frozen backbone (FP16): ~7 GB
ControlNet (FP32):      ~2 GB
Activations (1 sample): ~2 GB
Optimiser (8-bit):      ~1 GB
                        ─────
Total:                 ~12 GB  ← safely within 16 GB
```

---

## 9. Directory & Code Design

### Why `src/` as a package?

All modules import each other cleanly:
```python
from src.preprocessing import sar_raw_to_pil
from src.dataset import SpaceNetSAR2EO
```

`scripts/` contains only thin CLI wrappers — all logic lives in `src/`.
This makes the code testable and re-importable from notebooks.

### Why `configs/config.py` (not YAML)?

- Python dataclass provides **type hints** and **IDE autocomplete**
- No external YAML parser needed
- Easy to override individual fields via CLI (`setattr(config, key, value)`)
- Can import `default_config` directly in notebooks

### Lazy Imports in Scripts

GPU-heavy imports (`torch`, `bitsandbytes`, `diffusers`) are placed inside
`if __name__ == '__main__':` so that `--help` works on any machine without
a CUDA GPU or the full Kaggle environment installed.

---

## 10. Configuration Management

All settings in [`configs/config.py`](./configs/config.py):

```python
@dataclass
class Config:
    # Data
    data_root: str = "/kaggle/input/spacenet-6-full/train/AOI_11_Rotterdam"
    image_size: int = 512

    # Models
    model_id: str = "/kaggle/input/runaway-stable-diffusion/sd-v1-5"
    controlnet_id: str = "lllyasviel/control_v11p_sd15_softedge"

    # Training
    learning_rate: float = 1e-8
    num_epochs: int = 20
    gradient_accumulation_steps: int = 8
    mixed_precision: str = "fp16"

    # Inference
    guidance_scale: float = 7.5
    num_inference_steps: int = 20

    # Evaluation
    eval_crop_size: int = 400
```

Override at runtime via CLI:
```bash
python scripts/run_train.py --num_epochs 30 --learning_rate 5e-9
```

---

## 11. Key Design Decisions

| Decision | Chosen Approach | Alternative Considered | Reason |
|----------|----------------|----------------------|--------|
| Conditioning method | ControlNet | LoRA / InstructPix2Pix | ControlNet gives spatial conditioning; LoRA only shifts style |
| ControlNet init | soft-edge checkpoint | Canny / random init | SAR resembles soft edges more than Canny edges |
| Training only ControlNet | Yes (freeze rest) | Full fine-tune | VRAM constraint; VAE/UNet already well-generalised |
| Optimiser | 8-bit AdamW | FP32 Adam | 4× less VRAM for optimiser states |
| Scheduler at inference | UniPCMultistep (20 steps) | DDIM (50 steps) | UniPC gives better quality/speed tradeoff |
| Guidance scale | 7.5 | 3.0 – 12.0 | Standard SD v1.5 default; too high → artefacts |
| SAR normalisation | [0, 1] (no extra norm) | [-1, 1] | ControlNet expects [0, 1] condition images |
| EO normalisation | [-1, 1] | [0, 1] | Stable Diffusion VAE expects [-1, 1] |

---

## 12. Known Limitations & Future Work

### Current Limitations

| Limitation | Impact | Mitigation |
|-----------|--------|------------|
| Only 20 epochs (Kaggle GPU quota) | Underfitting possible | Resume from checkpoint when GPU quota resets |
| Batch size 1 | Slow convergence | Gradient accumulation ×8 compensates |
| Single city dataset (Rotterdam) | Geographic generalisation unknown | Test on AOI_2_Las_Vegas tiles |
| Fixed 512×512 tiles | Large scenes need tiling | Implement sliding window inference |
| No post-processing sharpening | Diffusion outputs can be slightly blurry | Add ESRGAN super-res step |

### Future Work

- [ ] Multi-city training (AOI_2, AOI_4, AOI_18)
- [ ] LoRA adapter on UNet in addition to ControlNet
- [ ] Comparison: pix2pix, CycleGAN, SAEGAN baselines
- [ ] Test-time augmentation (TTA) averaging for sharper outputs
- [ ] FastAPI inference endpoint
- [ ] Automatic1111 WebUI integration via custom ControlNet model

---

*This document should be updated whenever major architectural decisions are made.*
