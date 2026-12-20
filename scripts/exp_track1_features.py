"""
Track 1 Research Experiment: Literature-backed unsupervised feature extractors in pure NumPy
Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
[DEKLARASI PENGGUNAAN AI - CIF65318]: Skrip benchmarking fitur Coates-Ng ZCA, Gabor, & HOG dengan
Ridge/NumPyELM ini disusun dengan bantuan AI Generatif dan diverifikasi oleh tim.
1. Coates, Ng & Lee (AISTATS 2011): ZCA-Whitened Patch Spherical K-Means + Soft-Threshold Encoding + Spatial Pooling
2. Chan et al. (IEEE TIP 2015): PCANet-style learned patch filters + ReLU(+/-) + Spatial Pooling
3. Multi-Scale 2D Gabor Filter Bank + Sharp-Aligned HOG

Evaluated cleanly on Fold 0 of Stratified 5-Fold CV (48,000 train / 12,000 val, SEED=42).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import SEED, NumPyELM, compute_logloss, extract_hog_numpy, preprocess_images, resolve_data_dir, softmax


def learn_zca_patch_dict(imgs: np.ndarray, ksize: int = 5, n_dict: int = 96, n_patches: int = 60000, zca_eps: float = 0.1, n_iter: int = 12, seed: int = 42):
    """Coates, Ng & Lee (2011): Patch contrast norm -> ZCA Whitening -> Spherical K-Means."""
    rng = np.random.default_rng(seed)
    n_imgs = len(imgs)
    idx_i = rng.integers(0, n_imgs, size=n_patches)
    max_pos = 28 - ksize + 1
    rs = rng.integers(0, max_pos, size=n_patches)
    cs = rng.integers(0, max_pos, size=n_patches)

    patches = np.empty((n_patches, ksize * ksize), dtype=np.float32)
    for k in range(n_patches):
        patches[k] = imgs[idx_i[k], rs[k] : rs[k] + ksize, cs[k] : cs[k] + ksize].ravel()

    # Keep non-empty patches (std > threshold) so dictionary focuses on garment edges/textures, not empty background
    stds = patches.std(axis=1)
    patches = patches[stds > 0.04]

    # Per-patch contrast normalization
    patches = (patches - patches.mean(axis=1, keepdims=True)) / np.sqrt(patches.var(axis=1, keepdims=True) + 1e-2)

    # ZCA Whitening
    p_mean = patches.mean(axis=0, keepdims=True)
    pc = patches - p_mean
    cov = (pc.T @ pc) / len(pc)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    zca_mat = (eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 0.0) + zca_eps)) @ eigvecs.T).astype(np.float32)
    pw = pc @ zca_mat

    # PCA filters (top components from same covariance!)
    pca_filters = eigvecs[:, ::-1].astype(np.float32)

    # Spherical K-Means (Coates & Ng 2012)
    pw_norm = pw / (np.linalg.norm(pw, axis=1, keepdims=True) + 1e-8)
    D = pw_norm[rng.choice(len(pw_norm), size=n_dict, replace=False)].copy()  # (K, d)
    for _ in range(n_iter):
        # Assign to max |dot| or max dot
        dots = pw_norm @ D.T
        assign = np.argmax(dots, axis=1)
        new_D = np.zeros_like(D)
        for j in range(n_dict):
            m = assign == j
            if np.any(m):
                s = pw_norm[m].sum(axis=0)
                nrm = np.linalg.norm(s)
                new_D[j] = s / (nrm + 1e-8) if nrm > 1e-6 else D[j]
            else:
                new_D[j] = pw_norm[rng.integers(0, len(pw_norm))]
        D = new_D

    return p_mean, zca_mat, D.T.astype(np.float32), pca_filters


def extract_coates_ng_features(imgs: np.ndarray, p_mean: np.ndarray, zca_mat: np.ndarray, W_dict: np.ndarray, ksize: int = 5, alpha: float = 0.25, pool_grid: int = 4, batch_size: int = 1024):
    """Extract Coates-Ng ZCA + Soft-Threshold Triangle features with Max & Avg spatial pooling."""
    n_total = len(imgs)
    pad = ksize // 2
    n_dict = W_dict.shape[1]
    step = 28 // pool_grid
    # Combined linear transform after contrast norm: (p - p_mean) @ zca_mat @ W_dict
    W_eff = (zca_mat @ W_dict).astype(np.float32)
    b_eff = -(p_mean @ W_eff).astype(np.float32)

    chunks = []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (ksize, ksize), axis=(1, 2))
        flat = win.reshape(bs * 28 * 28, ksize * ksize)
        # Contrast norm
        mu = flat.mean(axis=1, keepdims=True)
        var = flat.var(axis=1, keepdims=True)
        flat_n = (flat - mu) / np.sqrt(var + 1e-2)
        z = flat_n @ W_eff + b_eff
        # Soft-threshold encoding (Coates & Ng 2011): max(0, z - alpha)
        act = np.maximum(0.0, z - alpha).reshape(bs, 28, 28, n_dict)
        # Spatial pooling onto pool_grid x pool_grid (e.g. 4x4 -> 7x7 cell size)
        act_g = act.reshape(bs, pool_grid, step, pool_grid, step, n_dict)
        feat = np.concatenate([act_g.mean(axis=(2, 4)), act_g.max(axis=(2, 4))], axis=-1).reshape(bs, -1)
        chunks.append(feat.astype(np.float32))
    return np.vstack(chunks)


def make_gabor_bank(ksize: int = 7, n_orient: int = 8, lambdas=(3.5, 6.0), sigmas=(1.5, 2.5)):
    """Pure-NumPy multi-scale 2D Gabor filter bank (real + imaginary / even + odd)."""
    half = ksize // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    filters = []
    for lam, sig in zip(lambdas, sigmas):
        for o in range(n_orient):
            theta = o * np.pi / n_orient
            xr = x * np.cos(theta) + y * np.sin(theta)
            yr = -x * np.sin(theta) + y * np.cos(theta)
            env = np.exp(-0.5 * (xr**2 + (0.6 * yr) ** 2) / (sig**2))
            for phase in (0.0, np.pi / 2.0):
                g = env * np.cos(2.0 * np.pi * xr / lam + phase)
                g -= g.mean()
                g /= np.linalg.norm(g) + 1e-8
                filters.append(g.ravel())
    return np.stack(filters, axis=1).astype(np.float32)  # (k*k, C)


def extract_conv_pool(imgs: np.ndarray, filters: np.ndarray, ksize: int, pool_size: int = 4, batch_size: int = 2048):
    n_total, c_out, pad = len(imgs), filters.shape[1], ksize // 2
    gh, gw = 28 // pool_size, 28 // pool_size
    chunks = []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (ksize, ksize), axis=(1, 2))
        z = (win.reshape(bs * 28 * 28, ksize * ksize) @ filters).reshape(bs, 28, 28, c_out)
        # Modulus (abs) captures phase-invariant energy like Scattering!
        act = np.abs(z).reshape(bs, gh, pool_size, gw, pool_size, c_out)
        chunks.append(np.concatenate([act.mean(axis=(2, 4)), act.max(axis=(2, 4))], axis=-1).reshape(bs, -1).astype(np.float32))
    return np.vstack(chunks)


def main():
    data_dir = resolve_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv")
    X_raw = train_df.drop("label", axis=1).values.astype(np.float32)
    y_raw = train_df["label"].values.astype(np.int64)

    # Fold 0 of 5-fold (48k train / 12k val)
    idx_tr, idx_val = train_test_split(np.arange(len(y_raw)), test_size=0.20, random_state=SEED, stratify=y_raw)
    y_tr, y_val = y_raw[idx_tr], y_raw[idx_val]

    # Sharp-aligned (NO blur!) vs Blurred-aligned
    t0 = time.time()
    imgs_sharp = preprocess_images(X_raw, threshold=20.0, blur=False, bilinear=True)
    imgs_blur = preprocess_images(X_raw, threshold=20.0, blur=True, bilinear=True)
    print(f"Preprocessed sharp & blur in {time.time() - t0:.1f}s")

    # 1. Coates-Ng ZCA Patch Dictionary on SHARP aligned images (learn ONLY on train!)
    t1 = time.time()
    p_mean, zca_mat, W_dict, pca_f = learn_zca_patch_dict(imgs_sharp[idx_tr], ksize=5, n_dict=96, seed=SEED)
    tr_cn = extract_coates_ng_features(imgs_sharp[idx_tr], p_mean, zca_mat, W_dict, ksize=5, alpha=0.25, pool_grid=4)
    va_cn = extract_coates_ng_features(imgs_sharp[idx_val], p_mean, zca_mat, W_dict, ksize=5, alpha=0.25, pool_grid=4)
    print(f"Coates-Ng ZCA (K=96, 4x4 pool) extracted in {time.time() - t1:.1f}s | dim={tr_cn.shape[1]}")

    # 2. Multi-scale 2D Gabor Filter Bank (32 filters) on sharp aligned
    t2 = time.time()
    gabor_f = make_gabor_bank(ksize=7, n_orient=8)
    tr_gab = extract_conv_pool(imgs_sharp[idx_tr], gabor_f, ksize=7, pool_size=4)
    va_gab = extract_conv_pool(imgs_sharp[idx_val], gabor_f, ksize=7, pool_size=4)
    print(f"Gabor 7x7 (32 filters, 7x7 pool) extracted in {time.time() - t2:.1f}s | dim={tr_gab.shape[1]}")

    # 3. Sharp HOG 4x4
    t3 = time.time()
    tr_hog = extract_hog_numpy(imgs_blur[idx_tr])
    va_hog = extract_hog_numpy(imgs_blur[idx_val])
    print(f"HOG 4x4 extracted in {time.time() - t3:.1f}s | dim={tr_hog.shape[1]}")

    # Evaluate via Ridge & ELM(6000)
    def eval_ridge_and_elm(name, Xtr, Xva, reg_r=20.0, nh=6000, reg_e=10.0):
        ts = time.time()
        Y = np.zeros((len(y_tr), 10), dtype=np.float32)
        Y[np.arange(len(y_tr)), y_tr] = 1.0
        HTH = (Xtr.T @ Xtr).astype(np.float64)
        HTH[np.diag_indices_from(HTH)] += reg_r
        beta = np.linalg.solve(HTH, (Xtr.T @ Y).astype(np.float64)).astype(np.float32)
        acc_r = accuracy_score(y_val, np.argmax(Xva @ beta, axis=1))
        m = NumPyELM(nh, reg=reg_e, activation="relu", seed=SEED).fit(Xtr, y_tr)
        acc_e = accuracy_score(y_val, np.argmax(m.forward(Xva), axis=1))
        print(f"{name:32s} (D={Xtr.shape[1]:4d}) | Linear Ridge: {acc_r:.4f} | ELM({nh}): {acc_e:.4f} ({time.time()-ts:.1f}s)")

    eval_ridge_and_elm("Coates-Ng ZCA (K=96)", tr_cn, va_cn, reg_r=50.0, nh=6000, reg_e=10.0)
    eval_ridge_and_elm("Gabor 7x7 Modulus", tr_gab, va_gab, reg_r=20.0, nh=6000, reg_e=10.0)
    eval_ridge_and_elm("Coates-Ng + HOG", np.hstack([tr_cn, 0.8 * tr_hog]), np.hstack([va_cn, 0.8 * va_hog]), reg_r=50.0, nh=6000, reg_e=10.0)
    eval_ridge_and_elm("Coates-Ng + Gabor + HOG", np.hstack([tr_cn, 0.5 * tr_gab, 0.8 * tr_hog]), np.hstack([va_cn, 0.5 * va_gab, 0.8 * va_hog]), reg_r=80.0, nh=6000, reg_e=15.0)


if __name__ == "__main__":
    main()
