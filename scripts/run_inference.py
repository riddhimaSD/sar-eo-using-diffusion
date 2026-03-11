"""
scripts/run_inference.py
========================
CLI entry point for batch SAR-to-EO image generation.

Usage (Kaggle — after training)
--------------------------------
    !python scripts/run_inference.py

Usage (custom paths)
--------------------
    python scripts/run_inference.py \\
        --data_root      /path/to/AOI_11_Rotterdam \\
        --model_id       /path/to/sd-v1-5 \\
        --checkpoint     /path/to/output_model/checkpoint \\
        --output_dir     ./generated_images \\
        --num_images     16 \\
        --num_steps      20 \\
        --guidance_scale 7.5
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Batch SAR-to-EO image generation using trained ControlNet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--controlnet_id", type=str, default=None,
                        help="ControlNet checkpoint path (overrides controlnet_id in config)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Accelerate checkpoint directory to load ControlNet weights from")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to save generated PNG triplets")
    parser.add_argument("--num_images", type=int, default=None,
                        dest="num_images_to_generate")
    parser.add_argument("--num_steps", type=int, default=None,
                        dest="num_inference_steps")
    parser.add_argument("--guidance_scale", type=float, default=None)

    args = parser.parse_args()
    config = Config()
    for key, value in vars(args).items():
        if value is not None:
            setattr(config, key, value)

    return config


if __name__ == "__main__":
    config = parse_args()

    # Lazy imports — only loaded when actually running (not for --help)
    import torch
    from accelerate import Accelerator
    from src.dataset import SpaceNetSAR2EO, get_transforms
    from src.models import load_frozen_models, load_controlnet
    from src.inference import generate_batch

    print("=" * 55)
    print("  SAR-to-EO Diffusion — Inference")
    print("=" * 55)
    print(f"  data_root      : {config.data_root}")
    print(f"  num_images     : {config.num_images_to_generate}")
    print(f"  num_steps      : {config.num_inference_steps}")
    print(f"  guidance_scale : {config.guidance_scale}")
    print(f"  output_dir     : {config.inference_output_dir}")
    print("=" * 55 + "\n")

    device = "cuda"
    weight_dtype = torch.float16

    # Load frozen backbone + trained ControlNet
    vae, unet, text_encoder, tokenizer, noise_scheduler = load_frozen_models(
        config.model_id, device=device
    )
    controlnet = load_controlnet(config.controlnet_id)

    # If a checkpoint is provided, load it via Accelerator
    if config.resume_path and os.path.isdir(config.resume_path):
        accelerator = Accelerator(mixed_precision="fp16")
        controlnet = accelerator.prepare(controlnet)
        accelerator.load_state(config.resume_path)
        controlnet = accelerator.unwrap_model(controlnet)
        print(f"✅  Loaded ControlNet weights from {config.resume_path}")

    # Move all to GPU in FP16
    for model in [vae, unet, text_encoder, controlnet]:
        model.to(device, dtype=weight_dtype)
        model.eval()

    models = {
        "controlnet": controlnet,
        "unet": unet,
        "vae": vae,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
    }

    # Dataset (no shuffle — deterministic for evaluation/demo)
    transform_target, transform_condition = get_transforms(config.image_size)
    dataset = SpaceNetSAR2EO(
        root_dir=config.data_root,
        transform_target=transform_target,
        transform_condition=transform_condition,
    )

    generate_batch(config, models, dataset, noise_scheduler.config)
