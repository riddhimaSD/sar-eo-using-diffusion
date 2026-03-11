"""
src/preprocessing.py
====================
Physics-aware SAR pre-processing utilities.

Functions
---------
lee_filter_fast       : Fast Lee speckle filter using uniform_filter.
build_sar_channels    : Converts 4-band SAR (HH/HV/VH/VV) to a 3-channel
                        physics-aware representation.
normalize_band        : Min-max normalise a numpy array to [0, 1].
sar_to_pil            : Full preprocessing pipeline: read → channels → PIL.
"""

import numpy as np
from scipy.ndimage import uniform_filter
from PIL import Image


# --------------------------------------------------------------------------- #
# Lee Filter
# --------------------------------------------------------------------------- #

def lee_filter_fast(img: np.ndarray, size: int = 5) -> np.ndarray:
    """
    Fast implementation of the Lee speckle-noise filter for SAR imagery.

    The Lee filter is an adaptive spatial filter that reduces speckle while
    preserving edges by weighting the local mean with a noise-dependent factor.

    Parameters
    ----------
    img  : 2-D float array — single SAR band.
    size : Window size (default 5).

    Returns
    -------
    Filtered 2-D float array of the same shape.
    """
    img_mean = uniform_filter(img, (size, size))
    img_sqr_mean = uniform_filter(img ** 2, (size, size))
    img_variance = img_sqr_mean - img_mean ** 2
    overall_variance = np.var(img)
    img_weights = img_variance / (img_variance + overall_variance + 1e-6)
    img_output = img_mean + img_weights * (img - img_mean)
    return img_output


# --------------------------------------------------------------------------- #
# Band normalisation
# --------------------------------------------------------------------------- #

def normalize_band(band: np.ndarray) -> np.ndarray:
    """
    Min-max normalise a 2-D band to [0, 1].

    Parameters
    ----------
    band : 2-D float array.

    Returns
    -------
    Normalised float array in [0, 1].
    """
    min_v = band.min()
    max_v = band.max()
    return (band - min_v) / (max_v - min_v + 1e-6)


# --------------------------------------------------------------------------- #
# Physics-aware SAR channel engineering
# --------------------------------------------------------------------------- #

def build_sar_channels(
    hh: np.ndarray,
    hv: np.ndarray,
    vh: np.ndarray,
    vv: np.ndarray,
) -> np.ndarray:
    """
    Build a 3-channel physics-aware SAR representation from the four
    polarimetric bands of SpaceNet-6.

    Channel definitions
    -------------------
    Ch 1 — Mean intensity   : (HH + HV + VH + VV) / 4
              Captures overall backscatter power.
    Ch 2 — Cross-pol diff   : |HH − VV|
              Highlights double-bounce scattering (buildings, trees).
    Ch 3 — Log VV/VH ratio  : log(1 + VV / (VH + ε))
              Volume scattering proxy (vegetation, soil moisture).

    Parameters
    ----------
    hh, hv, vh, vv : 2-D float arrays — individual SAR polarisation bands.

    Returns
    -------
    uint8 ndarray of shape (H, W, 3) ready for PIL.Image.fromarray().
    """
    ch1_intensity = np.mean([hh, hv, vh, vv], axis=0)
    ch2_difference = np.abs(hh - vv)
    ch3_ratio = np.log1p(vv / (vh + 1e-6))

    sar_combined = np.stack(
        [
            normalize_band(ch1_intensity),
            normalize_band(ch2_difference),
            normalize_band(ch3_ratio),
        ],
        axis=-1,
    )
    return (sar_combined * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# End-to-end convenience helper
# --------------------------------------------------------------------------- #

def sar_raw_to_pil(sar_raw: np.ndarray, apply_lee: bool = False, lee_size: int = 5) -> Image.Image:
    """
    Full SAR preprocessing pipeline.

    Parameters
    ----------
    sar_raw    : (4, H, W) float array — [HH, HV, VH, VV].
    apply_lee  : If True, apply Lee filter to each band before channel
                 engineering (optional, adds ~50 ms per tile).
    lee_size   : Lee filter window size.

    Returns
    -------
    PIL.Image in RGB mode.
    """
    hh, hv, vh, vv = sar_raw[0], sar_raw[1], sar_raw[2], sar_raw[3]

    if apply_lee:
        hh = lee_filter_fast(hh, lee_size)
        hv = lee_filter_fast(hv, lee_size)
        vh = lee_filter_fast(vh, lee_size)
        vv = lee_filter_fast(vv, lee_size)

    sar_img = build_sar_channels(hh, hv, vh, vv)
    return Image.fromarray(sar_img)
