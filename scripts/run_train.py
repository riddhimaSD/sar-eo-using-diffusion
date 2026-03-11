"""
scripts/run_train.py
====================
CLI entry point for training the SAR-to-EO ControlNet.

Usage (Kaggle)
--------------
    !python scripts/run_train.py

Usage (custom paths)
--------------------
    python scripts/run_train.py \\
        --data_root /path/to/AOI_11_Rotterdam \\
        --model_id  /path/to/sd-v1-5 \\
        --output_dir ./outputs \\
        --num_epochs 20 \\
        --learning_rate 1e-8
"""

import argparse
import sys
import os

# Allow running from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Train SAR-to-EO ControlNet on SpaceNet-6",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--data_root", type=str, default=None,
                        help="Path to AOI_XX_<city> directory")
    # Models
    parser.add_argument("--model_id", type=str, default=None,
                        help="Local path or HF hub ID for Stable Diffusion v1.5")
    parser.add_argument("--controlnet_id", type=str, default=None,
                        help="Local path or HF hub ID for ControlNet initialisation")
    # Training
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--mixed_precision", type=str, default=None,
                        choices=["fp16", "bf16", "no"])
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save checkpoints")
    parser.add_argument("--resume_path", type=str, default=None,
                        help="Path to a previous Accelerate checkpoint to resume from")
    parser.add_argument("--save_every_n_epochs", type=int, default=None,
                        help="Save checkpoint every N epochs")

    args = parser.parse_args()

    # Start from defaults; override only what was explicitly provided
    config = Config()
    for key, value in vars(args).items():
        if value is not None:
            setattr(config, key, value)

    return config


if __name__ == "__main__":
    config = parse_args()

    # Lazy import — only loaded when actually running (not for --help)
    from src.train import train

    print("=" * 55)
    print("  SAR-to-EO Diffusion — Training")
    print("=" * 55)
    print(f"  data_root     : {config.data_root}")
    print(f"  model_id      : {config.model_id}")
    print(f"  controlnet_id : {config.controlnet_id}")
    print(f"  learning_rate : {config.learning_rate}")
    print(f"  num_epochs    : {config.num_epochs}")
    print(f"  output_dir    : {config.output_dir}")
    print("=" * 55 + "\n")

    train(config)
