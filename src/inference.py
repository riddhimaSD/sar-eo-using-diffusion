"""
src/inference.py
================
Batch inference: generate EO images from SAR inputs using the trained ControlNet.

Public API
----------
get_text_embeddings : Encode positive + negative prompts for CFG.
tensor_to_pil       : Convert a normalised tensor back to a PIL image.
run_diffusion_step  : Single denoising step (ControlNet + UNet + CFG).
generate_batch      : Full batch generation loop with triplet visualisation.
"""

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import UniPCMultistepScheduler
from PIL import Image
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# Prompt helpers
# --------------------------------------------------------------------------- #

def get_text_embeddings(tokenizer, text_encoder, prompt: str, neg_prompt: str = "", device: str = "cuda"):
    """
    Encode a positive and negative prompt for Classifier-Free Guidance.

    Returns
    -------
    Tensor of shape (2 × batch_size, seq_len, embed_dim) — uncond stacked first.
    """
    text_input = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = text_encoder(text_input.input_ids.to(device))[0]

    uncond_input = tokenizer(
        neg_prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    uncond_embeddings = text_encoder(uncond_input.input_ids.to(device))[0]

    return torch.cat([uncond_embeddings, text_embeddings])


# --------------------------------------------------------------------------- #
# Tensor → PIL
# --------------------------------------------------------------------------- #

def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a [-1, 1] or [0, 1] CHW float tensor to a uint8 PIL image.

    Handles the SD EO convention ([-1, 1]) via the * 0.5 + 0.5 shift.
    """
    img = tensor.cpu().detach()
    img = (img * 0.5 + 0.5).clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()
    return Image.fromarray((img * 255).astype(np.uint8))


# --------------------------------------------------------------------------- #
# Single denoising step
# --------------------------------------------------------------------------- #

def run_diffusion_step(
    latent_model_input,
    t,
    sar_cond_input,
    text_embeddings,
    controlnet,
    unet,
    scheduler,
    latents,
    weight_dtype,
    guidance_scale: float = 7.5,
):
    """
    Execute one denoising step using ControlNet + UNet + Classifier-Free Guidance.

    Parameters
    ----------
    latent_model_input : Duplicated latents (for CFG) — shape (2*B, 4, 64, 64).
    t                  : Current timestep.
    sar_cond_input     : Duplicated SAR condition tensor.
    text_embeddings    : Stacked uncond + cond embeddings.
    controlnet         : ControlNet (eval mode).
    unet               : Frozen UNet (eval mode).
    scheduler          : UniPCMultistepScheduler.
    latents            : Current denoising latents — shape (B, 4, 64, 64).
    weight_dtype       : torch.float16.
    guidance_scale     : CFG weight (default 7.5).

    Returns
    -------
    Updated latents after denoising step.
    """
    latent_model_input = scheduler.scale_model_input(latent_model_input, t)

    down_block_res_samples, mid_block_res_sample = controlnet(
        latent_model_input,
        t,
        encoder_hidden_states=text_embeddings,
        controlnet_cond=sar_cond_input,
        return_dict=False,
    )

    down_block_res_samples = [s.to(dtype=weight_dtype) for s in down_block_res_samples]
    mid_block_res_sample = mid_block_res_sample.to(dtype=weight_dtype)

    noise_pred = unet(
        latent_model_input,
        t,
        encoder_hidden_states=text_embeddings,
        down_block_additional_residuals=down_block_res_samples,
        mid_block_additional_residual=mid_block_res_sample,
    ).sample

    # Apply CFG
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

    return scheduler.step(noise_pred, t, latents).prev_sample


# --------------------------------------------------------------------------- #
# Batch generation loop
# --------------------------------------------------------------------------- #

def generate_batch(config, models: dict, dataset, noise_scheduler_config):
    """
    Generate *config.num_images_to_generate* SAR→EO image triplets and save them.

    Each output is saved as a PNG showing [SAR Input | Generated EO | Ground Truth EO].

    Parameters
    ----------
    config               : configs.config.Config
    models               : Dict with keys:
                             - "controlnet"    (eval, FP16)
                             - "unet"          (eval, FP16)
                             - "vae"           (eval, FP16)
                             - "text_encoder"  (eval, FP16)
                             - "tokenizer"
    dataset              : SpaceNetSAR2EO instance
    noise_scheduler_config : config dict from noise_scheduler (for scheduler init)
    """
    os.makedirs(config.inference_output_dir, exist_ok=True)

    device = "cuda"
    weight_dtype = torch.float16

    controlnet = models["controlnet"]
    unet = models["unet"]
    vae = models["vae"]
    text_encoder = models["text_encoder"]
    tokenizer = models["tokenizer"]

    # Set all to eval mode
    for model in [controlnet, unet, vae, text_encoder]:
        model.eval()

    scheduler = UniPCMultistepScheduler.from_config(noise_scheduler_config)

    print(f"🚀  Generating {config.num_images_to_generate} SAR→EO image pairs ...")

    for i in range(config.num_images_to_generate):
        print(f"\nImage {i + 1}/{config.num_images_to_generate}")

        # Pick a random sample
        sample_idx = random.randint(0, len(dataset) - 1)
        sample_pair = dataset[sample_idx]

        sar_tensor = (
            sample_pair["conditioning_pixel_values"]
            .to(device, dtype=weight_dtype)
            .unsqueeze(0)
        )

        text_embeddings = get_text_embeddings(
            tokenizer,
            text_encoder,
            config.positive_prompt,
            neg_prompt=config.negative_prompt,
            device=device,
        )

        # Initial noise latents
        latents = torch.randn((1, 4, 64, 64), device=device, dtype=weight_dtype)

        scheduler.set_timesteps(config.num_inference_steps)

        with torch.no_grad():
            for t in tqdm(scheduler.timesteps, leave=False):
                latent_model_input = torch.cat([latents] * 2)
                sar_cond_input = torch.cat([sar_tensor] * 2)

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
                    guidance_scale=config.guidance_scale,
                )

        # Decode latents → image
        latents_decode = (1 / 0.18215) * latents
        image_tensor = vae.decode(latents_decode).sample
        generated_image = tensor_to_pil(image_tensor[0])

        # Display triplet: SAR | Generated | Ground Truth
        sar_display = tensor_to_pil(sample_pair["conditioning_pixel_values"])
        eo_display = tensor_to_pil(sample_pair["pixel_values"])

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        axs[0].imshow(sar_display);   axs[0].set_title(f"Input SAR (idx {sample_idx})");  axs[0].axis("off")
        axs[1].imshow(generated_image); axs[1].set_title(f"Generated EO #{i + 1}");       axs[1].axis("off")
        axs[2].imshow(eo_display);    axs[2].set_title("Ground Truth EO");                 axs[2].axis("off")

        save_path = os.path.join(
            config.inference_output_dir, f"output_{i:03d}_idx{sample_idx}.png"
        )
        plt.savefig(save_path, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"    Saved → {save_path}")

    print(f"\n✅  All {config.num_images_to_generate} images saved to {config.inference_output_dir}")
