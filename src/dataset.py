"""
src/dataset.py
==============
PyTorch Dataset and DataLoader factory for the SpaceNet-6 SAR-EO dataset.

Public API
----------
SpaceNetSAR2EO   : torch.utils.data.Dataset
get_transforms   : Returns (transform_target, transform_condition) torchvision pipelines.
get_dataloader   : Factory that creates a DataLoader from a Config.
"""

import torch
import rasterio
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .preprocessing import sar_raw_to_pil


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #

def get_transforms(img_size: int = 512):
    """
    Returns the two separate transform pipelines required by the diffusion model.

    Target (EO/Optical)
        Resize → ToTensor → Normalize to [-1, 1]   (Stable Diffusion convention)

    Condition (SAR)
        Resize → ToTensor                           (ControlNet expects [0, 1])

    Parameters
    ----------
    img_size : Square crop/resize target (default 512).

    Returns
    -------
    (transform_target, transform_condition)
    """
    transform_target = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # → [-1, 1]
        ]
    )

    # NOTE: Do NOT add Normalize here — ToTensor already gives [0, 1]
    transform_condition = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ]
    )

    return transform_target, transform_condition


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class SpaceNetSAR2EO(Dataset):
    """
    SpaceNet-6 paired SAR ↔ Electro-Optical dataset.

    Directory layout expected
    -------------------------
    root_dir/
        SAR-Intensity/   *.tif   (4-band: HH, HV, VH, VV)
        PS-RGB/          *.tif   (3-band: R, G, B)

    Tile pairing
    ------------
    Files are matched by the last 3 underscore-separated parts of the stem,
    e.g. ``SN6_Train_AOI_11_Rotterdam_SAR-Intensity_20190804T113217Z_tile_8847.tif``
    matches ``SN6_Train_AOI_11_Rotterdam_PS-RGB_20190804T103015Z_tile_8847.tif``.

    Parameters
    ----------
    root_dir            : Path to AOI_XX_<city> directory.
    transform_target    : Transform applied to the EO (optical) image.
    transform_condition : Transform applied to the SAR (condition) image.
    apply_lee           : Apply Lee filter during SAR preprocessing.
    """

    def __init__(
        self,
        root_dir: str,
        transform_target=None,
        transform_condition=None,
        apply_lee: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.transform_target = transform_target
        self.transform_condition = transform_condition
        self.apply_lee = apply_lee

        sar_dir = self.root_dir / "SAR-Intensity"
        eo_dir = self.root_dir / "PS-RGB"

        sar_files = sorted(sar_dir.glob("*.tif"))

        self.paired_files: list[tuple[Path, Path]] = []
        for sar_path in sar_files:
            tile_id = "_".join(sar_path.stem.split("_")[-3:])
            eo_matches = list(eo_dir.glob(f"*{tile_id}.tif"))
            if eo_matches:
                self.paired_files.append((sar_path, eo_matches[0]))

        print(f"✅  Found {len(self.paired_files)} paired SAR/EO tiles in {root_dir}")

    # ---------------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.paired_files)

    # ---------------------------------------------------------------------- #

    def __getitem__(self, idx: int) -> dict:
        sar_path, eo_path = self.paired_files[idx]

        # --- SAR -----------------------------------------------------------
        with rasterio.open(sar_path) as src:
            sar_raw = src.read().astype(np.float32)   # (4, H, W)

        sar_pil = sar_raw_to_pil(sar_raw, apply_lee=self.apply_lee)

        # --- EO ------------------------------------------------------------
        with rasterio.open(eo_path) as src:
            eo = src.read()                           # (3, H, W)
        eo_pil = Image.fromarray(np.moveaxis(eo, 0, -1).astype(np.uint8))

        # --- Transforms (same geometric seed for consistency) --------------
        # Use a single integer seed so that Resize/RandomCrop are identical
        # for both images, while the Normalize steps differ intentionally.
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())

        if self.transform_condition is not None:
            torch.manual_seed(seed)
            sar_tensor = self.transform_condition(sar_pil)

        if self.transform_target is not None:
            torch.manual_seed(seed)
            eo_tensor = self.transform_target(eo_pil)

        return {
            "pixel_values": eo_tensor,                    # EO  : [-1, 1]
            "conditioning_pixel_values": sar_tensor,      # SAR : [ 0, 1]
        }


# --------------------------------------------------------------------------- #
# DataLoader factory
# --------------------------------------------------------------------------- #

def get_dataloader(config, shuffle: bool = True) -> DataLoader:
    """
    Build a DataLoader from *config* (a ``Config`` instance).

    Parameters
    ----------
    config  : configs.config.Config
    shuffle : Shuffle for training; set False for evaluation.

    Returns
    -------
    torch.utils.data.DataLoader
    """
    transform_target, transform_condition = get_transforms(config.image_size)

    dataset = SpaceNetSAR2EO(
        root_dir=config.data_root,
        transform_target=transform_target,
        transform_condition=transform_condition,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=shuffle,
        num_workers=config.dataloader_num_workers,
        pin_memory=True,
    )
    return loader
