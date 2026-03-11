"""
src/train.py
============
Training loop for the SAR-to-EO ControlNet fine-tuning.

Entry point for scripts/run_train.py.

Public API
----------
encode_prompt : Tokenise and embed a text prompt via the CLIP text encoder.
train         : Full training loop (uses Accelerate for mixed precision + grad accum).
"""

import gc
import os

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from tqdm import tqdm

from configs.config import Config
from .dataset import get_dataloader
from .models import (
    load_frozen_models,
    load_controlnet,
    setup_optimizer,
    setup_lr_scheduler,
)


# --------------------------------------------------------------------------- #
# Prompt encoding helper
# --------------------------------------------------------------------------- #

def encode_prompt(tokenizer, text_encoder, prompt: str, batch_size: int, device, dtype):
    """
    Tokenise *prompt* and return CLIP embeddings.

    Parameters
    ----------
    tokenizer    : CLIPTokenizer
    text_encoder : CLIPTextModel (frozen, FP16)
    prompt       : Text string (same prompt used for entire batch).
    batch_size   : Number of samples in the batch.
    device       : Target device.
    dtype        : Weight dtype (fp16 during training).

    Returns
    -------
    Tensor of shape (batch_size, seq_len, embed_dim).
    """
    inputs = tokenizer(
        [prompt] * batch_size,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    return text_encoder(inputs.input_ids.to(device))[0].to(dtype=dtype)


# --------------------------------------------------------------------------- #
# Main training function
# --------------------------------------------------------------------------- #

def train(config: Config) -> None:
    """
    Fine-tune ControlNet on SpaceNet-6 SAR→EO pairs.

    Steps
    -----
    1. Setup Accelerator (mixed precision, gradient accumulation).
    2. Load frozen SD-v1.5 backbone + trainable ControlNet.
    3. Optionally resume from a previous checkpoint.
    4. Run training loop — for each batch:
       a. Encode EO image to VAE latents.
       b. Add DDPM noise at a random timestep.
       c. Forward ControlNet with SAR condition.
       d. Forward frozen UNet.
       e. MSE loss against predicted noise.
       f. Backward + step.
    5. Save model checkpoint every N epochs.

    Parameters
    ----------
    config : configs.config.Config
    """

    # 1. Cleanup GPU memory before starting
    torch.cuda.empty_cache()
    gc.collect()

    # 2. Accelerator
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        project_dir=config.output_dir,
    )
    os.makedirs(config.output_dir, exist_ok=True)

    # 3. Load models
    vae, unet, text_encoder, tokenizer, noise_scheduler = load_frozen_models(
        config.model_id, device=accelerator.device
    )
    controlnet = load_controlnet(config.controlnet_id)

    # 4. Dataloader
    train_dataloader = get_dataloader(config, shuffle=True)

    # 5. Optimiser & LR scheduler
    optimizer = setup_optimizer(controlnet, lr=config.learning_rate)

    num_update_steps = (
        len(train_dataloader) * config.num_epochs
    ) // config.gradient_accumulation_steps

    lr_scheduler = setup_lr_scheduler(optimizer, num_training_steps=num_update_steps)

    # 6. Prepare with Accelerator (handles device placement & FP16 casting)
    controlnet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        controlnet, optimizer, train_dataloader, lr_scheduler
    )

    # 7. Optional: resume from checkpoint
    if os.path.isdir(config.resume_path):
        print(f"🔄  Resuming from checkpoint: {config.resume_path}")
        accelerator.load_state(config.resume_path)
        # Force LR back to config value (checkpoint may have stale value)
        for param_group in optimizer.param_groups:
            param_group["lr"] = config.learning_rate
        print("✅  Checkpoint loaded — weights and optimizer state restored.")
    else:
        print(f"⚠️  No checkpoint found at '{config.resume_path}'. Training from scratch.")

    # 8. Training loop
    weight_dtype = torch.float16 if config.mixed_precision == "fp16" else torch.float32
    print(f"\n🚀  Starting training for {config.num_epochs} epochs ...")

    for epoch in range(config.num_epochs):
        progress_bar = tqdm(
            total=len(train_dataloader),
            disable=not accelerator.is_local_main_process,
            desc=f"Epoch {epoch + 1}/{config.num_epochs}",
        )
        epoch_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(controlnet):
                # A. Move to device
                pixel_values = batch["pixel_values"].to(
                    device=accelerator.device, dtype=weight_dtype
                )
                sar_condition = batch["conditioning_pixel_values"].to(
                    device=accelerator.device, dtype=weight_dtype
                )

                # B. Encode EO images to latent space via frozen VAE
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * 0.18215   # VAE scaling factor

                # C. Sample random noise and timesteps
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # D. Encode text prompt
                encoder_hidden_states = encode_prompt(
                    tokenizer,
                    text_encoder,
                    config.train_prompt,
                    bsz,
                    latents.device,
                    weight_dtype,
                )

                # E. ControlNet forward (SAR conditioning)
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=sar_condition,
                    return_dict=False,
                )

                # F. Cast residuals to match UNet dtype
                down_block_res_samples = [
                    s.to(dtype=weight_dtype) for s in down_block_res_samples
                ]
                mid_block_res_sample = mid_block_res_sample.to(dtype=weight_dtype)

                # G. UNet forward pass
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample

                # H. MSE loss (predict the noise)
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                # I. Backward + step
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            progress_bar.update(1)
            progress_bar.set_postfix(loss=loss.detach().item())
            epoch_loss += loss.detach().item()

        avg_loss = epoch_loss / len(train_dataloader)
        print(f"    Epoch {epoch + 1} avg loss: {avg_loss:.6f}")

        # Save checkpoint every N epochs
        if (epoch + 1) % config.save_every_n_epochs == 0:
            ckpt_path = os.path.join(config.output_dir, "checkpoint")
            accelerator.save_state(ckpt_path)
            print(f"💾  Checkpoint saved → {ckpt_path}")

    print("\n🎉  Training complete!")
