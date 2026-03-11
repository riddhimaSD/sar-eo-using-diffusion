"""
configs/config.py
=================
Central configuration for the SAR-to-EO Diffusion project.
Change values here rather than hunting through individual scripts.
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    data_root: str = "/kaggle/input/spacenet-6-full/train/AOI_11_Rotterdam"
    image_size: int = 512

    # ------------------------------------------------------------------ #
    # Models
    # ------------------------------------------------------------------ #
    model_id: str = "/kaggle/input/runaway-stable-diffusion/sd-v1-5"
    controlnet_id: str = "lllyasviel/control_v11p_sd15_softedge"

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    learning_rate: float = 1e-8
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_epochs: int = 20
    mixed_precision: str = "fp16"          # "fp16" | "bf16" | "no"
    output_dir: str = "/kaggle/working/output_model"
    resume_path: str = "/kaggle/input/stable-diffusion-checkpoint/output_model/checkpoint"
    save_every_n_epochs: int = 5
    dataloader_num_workers: int = 2

    # ------------------------------------------------------------------ #
    # Training prompt
    # ------------------------------------------------------------------ #
    train_prompt: str = (
        "Orthorectified optical satellite imagery, top-down nadir view, "
        "remote sensing, photorealistic, 8k uhd, highly detailed texture"
    )

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    inference_output_dir: str = "/kaggle/working/batch_outputs"
    num_images_to_generate: int = 32
    num_inference_steps: int = 20
    guidance_scale: float = 7.5

    positive_prompt: str = (
        "Orthorectified optical satellite imagery, top-down nadir view, "
        "remote sensing, photorealistic, 8k uhd, highly detailed texture"
    )
    negative_prompt: str = (
        "cartoon, painting, illustration, video game, 3d render, cgi, "
        "unnatural shadows, high contrast, oversaturated, noise, "
        "artifacts, low quality, blurry"
    )

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    eval_batch_size: int = 4
    eval_crop_size: int = 400           # centre-crop to exclude grey padding
    eval_num_steps: int = 20
    eval_guidance_scale: float = 7.5


# Convenience singleton — import this wherever you need defaults
default_config = Config()
