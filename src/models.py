"""
src/models.py
=============
Model loading and setup helpers for the SAR-to-EO Diffusion pipeline.

Public API
----------
load_frozen_models   : Load SD-v1.5 components (VAE, UNet, text encoder,
                       tokenizer, noise scheduler) in frozen FP16.
load_controlnet      : Load (or reload) ControlNet in trainable FP32.
setup_optimizer      : Create 8-bit AdamW for ControlNet parameters.
"""

import torch
import bitsandbytes as bnb
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer


# --------------------------------------------------------------------------- #
# Frozen backbone (VAE, UNet, text encoder)
# --------------------------------------------------------------------------- #

def load_frozen_models(model_id: str, device: str, dtype: torch.dtype = torch.float16):
    """
    Load the Stable Diffusion v1.5 backbone components in FP16 and freeze them.

    Only the ControlNet is trained; these components must remain frozen to
    keep VRAM usage within Kaggle P100 limits.

    Parameters
    ----------
    model_id : Local path or HF hub ID for SD-v1.5.
    device   : Target device ("cuda" or "cpu").
    dtype    : Weight dtype for frozen components (default fp16).

    Returns
    -------
    Tuple of (vae, unet, text_encoder, tokenizer, noise_scheduler)
    """
    print("⏳  Loading frozen SD-v1.5 backbone components ...")

    tokenizer = CLIPTokenizer.from_pretrained(
        model_id, use_safetensors=False, subfolder="tokenizer"
    )

    noise_scheduler = DDPMScheduler.from_pretrained(
        model_id, use_safetensors=False, subfolder="scheduler"
    )

    vae = AutoencoderKL.from_pretrained(
        model_id, use_safetensors=False, subfolder="vae", torch_dtype=dtype
    ).to(device)

    unet = UNet2DConditionModel.from_pretrained(
        model_id, use_safetensors=False, subfolder="unet", torch_dtype=dtype
    ).to(device)

    text_encoder = CLIPTextModel.from_pretrained(
        model_id, use_safetensors=False, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)

    # Freeze — no gradients needed on these components
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    print("✅  Backbone loaded and frozen.")
    print(f"    GPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    return vae, unet, text_encoder, tokenizer, noise_scheduler


# --------------------------------------------------------------------------- #
# ControlNet (trainable, FP32)
# --------------------------------------------------------------------------- #

def load_controlnet(controlnet_id: str) -> ControlNetModel:
    """
    Load a ControlNet in trainable float32.

    We initialise from a soft-edge pre-trained checkpoint because SAR imagery
    shares structural similarity with edge maps (high-contrast boundaries).

    Parameters
    ----------
    controlnet_id : HF hub ID or local path.

    Returns
    -------
    ControlNetModel in training mode with gradient checkpointing enabled.
    """
    print(f"🔄  Loading ControlNet from {controlnet_id} in Float32 ...")
    controlnet = ControlNetModel.from_pretrained(controlnet_id)
    controlnet.enable_gradient_checkpointing()   # critical for VRAM
    controlnet.train()
    print("✅  ControlNet ready for training.")
    return controlnet


# --------------------------------------------------------------------------- #
# Optimiser
# --------------------------------------------------------------------------- #

def setup_optimizer(controlnet: ControlNetModel, lr: float):
    """
    Create an 8-bit AdamW optimiser for the ControlNet parameters.

    8-bit quantised states reduce optimiser VRAM by ~4× compared to FP32 Adam.

    Parameters
    ----------
    controlnet : ControlNetModel to optimise.
    lr         : Initial learning rate.

    Returns
    -------
    bnb.optim.AdamW8bit instance.
    """
    optimizer = bnb.optim.AdamW8bit(controlnet.parameters(), lr=lr)
    return optimizer


# --------------------------------------------------------------------------- #
# LR Scheduler
# --------------------------------------------------------------------------- #

def setup_lr_scheduler(optimizer, num_training_steps: int, num_warmup_steps: int = 0):
    """
    Constant LR schedule (no decay) — appropriate for low-lr fine-tuning.

    Parameters
    ----------
    optimizer           : PyTorch-compatible optimiser.
    num_training_steps  : Total update steps (epochs × steps_per_epoch // grad_accum).
    num_warmup_steps    : Linear warmup steps (default 0).

    Returns
    -------
    diffusers LR scheduler.
    """
    return get_scheduler(
        "constant",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
