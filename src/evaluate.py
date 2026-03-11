"""
src/evaluate.py
===============
Standardised evaluation of the SAR-to-EO generation quality.

Metrics
-------
PSNR   : Peak Signal-to-Noise Ratio     (higher = better)
SSIM   : Structural Similarity Index    (higher = better)
LPIPS  : Perceptual similarity (VGG)    (lower  = better)
FID    : Fréchet Inception Distance     (lower  = better)
SCC    : Spatial Correlation Coefficient via Laplacian (higher = better)

Public API
----------
calculate_scc    : Batch SCC computation.
postprocess      : Un-normalise EO tensors from [-1, 1] to [0, 1].
crop_valid_area  : Centre-crop to remove grey padding.
run_evaluation   : Full evaluation loop.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchmetrics.image import (
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
    FrechetInceptionDistance,
)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from diffusers import UniPCMultistepScheduler

from .inference import get_text_embeddings, run_diffusion_step


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def postprocess(tensor: torch.Tensor) -> torch.Tensor:
    """Un-normalise EO images from [-1, 1] SD convention → [0, 1]."""
    return (tensor * 0.5 + 0.5).clamp(0, 1)


def crop_valid_area(tensor: torch.Tensor, size: int = 400) -> torch.Tensor:
    """
    Centre-crop to *size* × *size* to exclude grey-bar padding at tile borders.
    """
    return TF.center_crop(tensor, (size, size))


def calculate_scc(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """
    Spatial Correlation Coefficient (SCC) using a Laplacian high-pass filter.

    Measures structural/edge correlation between generated and ground-truth images.

    Parameters
    ----------
    img1, img2 : Float tensors of shape (B, C, H, W) in [0, 1].

    Returns
    -------
    Mean SCC score (scalar tensor).
    """
    kernel = torch.tensor(
        [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=torch.float32
    ).to(img1.device)
    kernel = kernel.view(1, 1, 3, 3).repeat(img1.shape[1], 1, 1, 1)

    img1_hp = F.conv2d(img1, kernel, padding=1, groups=img1.shape[1])
    img2_hp = F.conv2d(img2, kernel, padding=1, groups=img2.shape[1])

    flat1 = img1_hp.view(img1_hp.shape[0], -1)
    flat2 = img2_hp.view(img2_hp.shape[0], -1)

    mean1 = torch.mean(flat1, dim=1, keepdim=True)
    mean2 = torch.mean(flat2, dim=1, keepdim=True)

    diff1 = flat1 - mean1
    diff2 = flat2 - mean2

    numerator = torch.sum(diff1 * diff2, dim=1)
    denominator = torch.sqrt(torch.sum(diff1 ** 2, dim=1)) * torch.sqrt(
        torch.sum(diff2 ** 2, dim=1)
    )
    return torch.mean(numerator / (denominator + 1e-8))


# --------------------------------------------------------------------------- #
# Evaluation loop
# --------------------------------------------------------------------------- #

def run_evaluation(config, models: dict, dataset, noise_scheduler_config) -> dict:
    """
    Evaluate the trained model against ground-truth EO images.

    Parameters
    ----------
    config                : configs.config.Config
    models                : Dict with keys: controlnet, unet, vae, text_encoder, tokenizer
    dataset               : SpaceNetSAR2EO instance
    noise_scheduler_config: config dict from noise_scheduler

    Returns
    -------
    Dict with keys: psnr, ssim, lpips, fid, scc (float values).
    """
    DEVICE = "cuda"
    weight_dtype = torch.float16

    controlnet = models["controlnet"]
    unet = models["unet"]
    vae = models["vae"]
    text_encoder = models["text_encoder"]
    tokenizer = models["tokenizer"]

    # Eval mode
    for model in [controlnet, unet, vae, text_encoder]:
        model.eval()

    # Metrics setup
    print("⏳  Initialising metrics ...")
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(DEVICE)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(DEVICE)
    fid_metric = FrechetInceptionDistance(feature=2048).to(DEVICE)
    scc_scores = []

    scheduler = UniPCMultistepScheduler.from_config(noise_scheduler_config)

    eval_loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.dataloader_num_workers,
    )

    prompt = config.positive_prompt
    neg_prompt = config.negative_prompt

    print(f"🚀  Running evaluation on {len(dataset)} samples ...")

    with torch.no_grad():
        for batch in tqdm(eval_loader, total=len(eval_loader)):
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=weight_dtype)
            sar_condition = batch["conditioning_pixel_values"].to(DEVICE, dtype=weight_dtype)
            batch_size = pixel_values.shape[0]

            # Generate images
            latents = torch.randn(
                (batch_size, 4, 64, 64), device=DEVICE, dtype=weight_dtype
            )
            text_embeddings = get_text_embeddings(
                tokenizer, text_encoder, prompt, neg_prompt, device=DEVICE
            ).unsqueeze(0).expand(batch_size, -1, -1, -1).reshape(
                batch_size * 2, *text_embeddings.shape[1:]  # type: ignore[name-defined]
            )

            scheduler.set_timesteps(config.eval_num_steps)

            for t in scheduler.timesteps:
                latent_model_input = torch.cat([latents] * 2)
                sar_cond_input = torch.cat([sar_condition] * 2)

                latents = run_diffusion_step(
                    latent_model_input=latent_model_input,
                    t=t,
                    sar_cond_input=sar_cond_input,
                    text_embeddings=text_embeddings,
                    controlnet=controlnet,
                    unet=unet,
                    scheduler=scheduler,
                    latents=latents,
                    weight_dtype=weight_dtype,
                    guidance_scale=config.eval_guidance_scale,
                )

            # Decode
            latents_decode = (1 / 0.18215) * latents
            generated_imgs = vae.decode(latents_decode).sample

            preds = postprocess(generated_imgs).float()
            target = postprocess(pixel_values).float()

            # Centre-crop to remove padding
            preds_cropped = crop_valid_area(preds, config.eval_crop_size)
            target_cropped = crop_valid_area(target, config.eval_crop_size)

            # Update pixel-level metrics
            psnr_metric.update(preds_cropped, target_cropped)
            ssim_metric.update(preds_cropped, target_cropped)
            lpips_metric.update(preds_cropped, target_cropped)
            scc_scores.append(calculate_scc(preds_cropped, target_cropped).item())

            # FID expects uint8 [0, 255]
            fid_preds = (preds_cropped * 255).to(torch.uint8)
            fid_target = (target_cropped * 255).to(torch.uint8)
            fid_metric.update(fid_target, real=True)
            fid_metric.update(fid_preds, real=False)

    results = {
        "psnr":  psnr_metric.compute().item(),
        "ssim":  ssim_metric.compute().item(),
        "lpips": lpips_metric.compute().item(),
        "scc":   float(np.mean(scc_scores)),
        "fid":   fid_metric.compute().item(),
    }

    print("\n" + "=" * 45)
    print("📊  EVALUATION RESULTS (Corrected FID + Cropped)")
    print("=" * 45)
    print(f"📈  PSNR  : {results['psnr']:.4f} dB")
    print(f"📐  SSIM  : {results['ssim']:.4f}")
    print(f"🧠  LPIPS : {results['lpips']:.4f}")
    print(f"🔗  SCC   : {results['scc']:.4f}")
    print(f"📉  FID   : {results['fid']:.4f}")
    print("=" * 45)

    return results
