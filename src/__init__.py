"""
Pure-NumPy JST package for the CIF65318 Fashion-MNIST competition.

Team 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065):
  - Alif Negifta Wibawaputra (245150200111066)
  - Adidharma Dewabrata (245150200111072)
  - Neval Pradipta Harimurti (245150207111065)

AI Assistance Declaration (CIF65318):
  Core NumPy ANN implementations in `src.models` and preprocessing utilities in `src.preprocessing`
  were developed with generative AI coding assistance and reviewed, verified, and understood by all team members.
"""

from .config import CLASS_NAMES, SEED, resolve_data_dir, resolve_output_dir
from .preprocessing import (
    build_hog_features,
    build_sobel_features,
    extract_hog_numpy,
    extract_sobel_xy,
    gaussian_blur_3x3,
    lrf_extract,
    make_orthogonal_filters,
    preprocess_images,
    shift_bilinear,
)
from .models import (
    NumPyAdaline,
    NumPyELM,
    NumPyLVQ,
    NumPyMLP,
    NumPyPerceptron,
    NumPyResMLP,
    compute_logloss,
    softmax,
)

__all__ = [
    "CLASS_NAMES",
    "SEED",
    "resolve_data_dir",
    "resolve_output_dir",
    "gaussian_blur_3x3",
    "shift_bilinear",
    "preprocess_images",
    "extract_sobel_xy",
    "extract_hog_numpy",
    "make_orthogonal_filters",
    "lrf_extract",
    "build_sobel_features",
    "build_hog_features",
    "softmax",
    "compute_logloss",
    "NumPyPerceptron",
    "NumPyAdaline",
    "NumPyLVQ",
    "NumPyELM",
    "NumPyMLP",
    "NumPyResMLP",
]
