"""
Literature-Backed Pure-NumPy Vision Feature & JST Benchmark (Fold-0: 48,000 train / 12,000 val, SEED=42)
Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
[DEKLARASI PENGGUNAAN AI - CIF65318]: Skrip eksperimen ini (ekstraksi fitur Gabor/PCANet/ZCA/HOG
serta pelatihan `NumPyResMLP` & `NumPyELM`) disusun dengan bantuan AI Generatif dan diverifikasi oleh tim.
Implements four seminal papers in 100% pure NumPy:
  1. Bruna & Mallat (IEEE TPAMI 2013): 1st & 2nd-Order 2D Gabor Wavelet Scattering (energy modulus)
  2. Coates, Ng & Lee (AISTATS 2011): ZCA-Whitened Patch Spherical K-Means Dictionary + Soft-Thresholding
  3. Chan et al. (IEEE TIP 2015): PCANet-style learned patch filters with +/- signed ReLU phase splitting
  4. Dalal & Triggs (CVPR 2005): Multi-Scale HOG (4x4 fine + 7x7 coarse)

Paired with:
  - Soft-denoised SHARP bilinear alignment (preserves fine garment edges instead of blurring them away!)
  - Multi-view image-level Shift-TTA (5 views: center + ±1px cardinal shifts)
  - Deep Residual MLP-Backpropagation (NumPyResMLP) with Mixup + Feature Dropout + Weight EMA + Final-Epoch Evaluation (ZERO early-stopping bias!)
  - Calibrated Nystrom / Ridge ELM on the unified representation
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import (
    SEED,
    NumPyELM,
    NumPyResMLP,
    compute_logloss,
    extract_hog_numpy,
    gaussian_blur_3x3,
    resolve_data_dir,
    shift_bilinear,
    softmax,
)


def align_soft_sharp(X_flat: np.ndarray, com_thr: float = 20.0, noise_floor: float = 8.0, extra_dy: float = 0.0, extra_dx: float = 0.0) -> tuple:
    """
    Compute CoM from 3x3 blurred foreground, then bilinearly align BOTH:
      - soft-denoised SHARP image: max(raw - noise_floor, 0) / (255 - noise_floor)
      - 3x3 blurred image: blurred / 255.0
    Supports (extra_dy, extra_dx) for exact image-level Shift-TTA!
    """
    imgs = X_flat.reshape(-1, 28, 28).astype(np.float32)
    blurred = gaussian_blur_3x3(imgs)
    fg = np.maximum(blurred - com_thr, 0.0)
    yy, xx = np.indices((28, 28), dtype=np.float32)
    mass = fg.sum(axis=(1, 2)) + 1e-6
    dy = np.clip(13.5 - (fg * yy).sum(axis=(1, 2)) / mass, -10.0, 10.0) + extra_dy
    dx = np.clip(13.5 - (fg * xx).sum(axis=(1, 2)) / mass, -10.0, 10.0) + extra_dx

    sharp_den = np.maximum(imgs - noise_floor, 0.0) / (255.0 - noise_floor)
    imgs_sharp = shift_bilinear(sharp_den, dy, dx).astype(np.float32)
    imgs_blur = (shift_bilinear(blurred, dy, dx) / 255.0).astype(np.float32)
    return imgs_sharp, imgs_blur


def make_gabor_pairs(ksize: int = 7, n_orient: int = 8, lambdas=(3.2, 5.5), sigmas=(1.3, 2.2)):
    """Return even (cos) and odd (sin) Gabor banks for true phase-invariant complex modulus sqrt(e^2 + o^2)."""
    half = ksize // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    even_f, odd_f = [], []
    for lam, sig in zip(lambdas, sigmas):
        for o in range(n_orient):
            theta = o * np.pi / n_orient
            xr = x * np.cos(theta) + y * np.sin(theta)
            yr = -x * np.sin(theta) + y * np.cos(theta)
            env = np.exp(-0.5 * (xr**2 + (0.65 * yr) ** 2) / (sig**2))
            ge = env * np.cos(2.0 * np.pi * xr / lam)
            go = env * np.sin(2.0 * np.pi * xr / lam)
            ge -= ge.mean(); ge /= np.linalg.norm(ge) + 1e-8
            go -= go.mean(); go /= np.linalg.norm(go) + 1e-8
            even_f.append(ge.ravel())
            odd_f.append(go.ravel())
    return np.stack(even_f, axis=1).astype(np.float32), np.stack(odd_f, axis=1).astype(np.float32)


def extract_gabor_scattering(imgs: np.ndarray, ge: np.ndarray, go: np.ndarray, ksize: int = 7, batch_size: int = 2048) -> np.ndarray:
    """
    1st-order complex Gabor modulus (Bruna & Mallat 2013):
      M_k = sqrt((x * g_even_k)^2 + (x * g_odd_k)^2)
    Pooled at 7x7 (4x4 avg+max) + 2nd-order coarse 4x4 spatial energy (2x2 gradient magnitude on M_k).
    """
    n_total, c_out, pad = len(imgs), ge.shape[1], ksize // 2
    chunks = []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (ksize, ksize), axis=(1, 2))
        flat = win.reshape(bs * 28 * 28, ksize * ksize)
        re = flat @ ge
        im = flat @ go
        mod = np.sqrt(re * re + im * im + 1e-8).reshape(bs, 28, 28, c_out)
        # 1st-order pooling onto 7x7 grid (avg + max -> 7*7*2*16 = 1568)
        m7 = mod.reshape(bs, 7, 4, 7, 4, c_out)
        f1 = np.concatenate([m7.mean(axis=(2, 4)), m7.max(axis=(2, 4))], axis=-1).reshape(bs, -1)
        # 2nd-order scattering proxy: spatial gradient magnitude of 1st-order modulus maps pooled onto 4x4 grid!
        # Captures co-occurrence / texture modulation (plaid, seams, cuffs)
        gx = np.abs(mod[:, :, 2:, :] - mod[:, :, :-2, :])[:, 1:-1, :, :]  # (bs, 26, 26, c_out)
        gy = np.abs(mod[:, 2:, :, :] - mod[:, :-2, :, :])[:, :, 1:-1, :]
        mod2 = np.sqrt(gx * gx + gy * gy + 1e-8)[:, 1:25, 1:25, :]  # (bs, 24, 24, c_out)
        m2_4 = mod2.reshape(bs, 4, 6, 4, 6, c_out).mean(axis=(2, 4)).reshape(bs, -1)  # 16*16 = 256
        chunks.append(np.hstack([f1, m2_4]).astype(np.float32))
    return np.vstack(chunks)


def learn_pcanet_and_coates(imgs_train: np.ndarray, ksize: int = 5, n_pca: int = 16, n_dict: int = 128, n_patches: int = 80000, seed: int = 42):
    """Learn BOTH Chan et al. (2015) PCANet patch filters AND Coates-Ng (2011) ZCA Spherical K-Means dictionary strictly on train."""
    rng = np.random.default_rng(seed)
    idx_i = rng.integers(0, len(imgs_train), size=n_patches)
    max_pos = 28 - ksize + 1
    rs = rng.integers(0, max_pos, size=n_patches)
    cs = rng.integers(0, max_pos, size=n_patches)
    patches = np.empty((n_patches, ksize * ksize), dtype=np.float32)
    for k in range(n_patches):
        patches[k] = imgs_train[idx_i[k], rs[k] : rs[k] + ksize, cs[k] : cs[k] + ksize].ravel()
    patches = patches[patches.std(axis=1) > 0.04]

    # 1. PCANet filters (patch mean-removed covariance eigenvectors)
    p_zm = patches - patches.mean(axis=1, keepdims=True)
    cov_raw = (p_zm.T @ p_zm) / len(p_zm)
    _, evecs_raw = np.linalg.eigh(cov_raw.astype(np.float64))
    pca_filters = evecs_raw[:, -n_pca:][:, ::-1].astype(np.float32)  # (25, n_pca)

    # 2. Coates-Ng ZCA + Spherical K-Means
    pn = p_zm / np.sqrt(patches.var(axis=1, keepdims=True) + 1e-2)
    p_mean = pn.mean(axis=0, keepdims=True)
    pc = pn - p_mean
    cov = (pc.T @ pc) / len(pc)
    evals, evecs = np.linalg.eigh(cov.astype(np.float64))
    zca = (evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 0.0) + 0.1)) @ evecs.T).astype(np.float32)
    pw = pc @ zca
    pw_norm = pw / (np.linalg.norm(pw, axis=1, keepdims=True) + 1e-8)

    D = pw_norm[rng.choice(len(pw_norm), size=n_dict, replace=False)].copy()
    for _ in range(15):
        assign = np.argmax(pw_norm @ D.T, axis=1)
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

    W_eff = (zca @ D.T).astype(np.float32)
    b_eff = -(p_mean @ W_eff).astype(np.float32)
    return pca_filters, W_eff, b_eff


def extract_pcanet_coates(imgs: np.ndarray, pca_f: np.ndarray, W_eff: np.ndarray, b_eff: np.ndarray, ksize: int = 5, alpha: float = 0.25, batch_size: int = 1024):
    """Extract signed-phase PCANet (+/- ReLU, 7x7 pool) + Coates-Ng ZCA soft-threshold (4x4 pool)."""
    n_total, pad = len(imgs), ksize // 2
    c_pca, c_dict = pca_f.shape[1], W_eff.shape[1]
    pca_chunks, cn_chunks = [], []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (ksize, ksize), axis=(1, 2))
        flat = win.reshape(bs * 28 * 28, ksize * ksize)
        mu = flat.mean(axis=1, keepdims=True)
        zm = flat - mu

        # PCANet signed phase: [ReLU(z), ReLU(-z)] pooled 7x7 avg+max -> 49 * 4 * 16 = 3136 (use max only -> 1568)
        zp = (zm @ pca_f).reshape(bs, 28, 28, c_pca)
        pos7 = np.maximum(0.0, zp).reshape(bs, 7, 4, 7, 4, c_pca)
        neg7 = np.maximum(0.0, -zp).reshape(bs, 7, 4, 7, 4, c_pca)
        f_pca = np.concatenate([pos7.max(axis=(2, 4)), neg7.max(axis=(2, 4)), pos7.mean(axis=(2, 4)), neg7.mean(axis=(2, 4))], axis=-1).reshape(bs, -1)
        pca_chunks.append(f_pca.astype(np.float32))

        # Coates-Ng soft-threshold (4x4 spatial grid -> 16 * 2 * 128 = 4096; avg+max)
        var = flat.var(axis=1, keepdims=True)
        fn = zm / np.sqrt(var + 1e-2)
        zc = np.maximum(0.0, fn @ W_eff + b_eff - alpha).reshape(bs, 28, 28, c_dict)
        zc4 = zc.reshape(bs, 4, 7, 4, 7, c_dict)
        f_cn = np.concatenate([zc4.mean(axis=(2, 4)), zc4.max(axis=(2, 4))], axis=-1).reshape(bs, -1)
        cn_chunks.append(f_cn.astype(np.float32))
    return np.vstack(pca_chunks), np.vstack(cn_chunks)


def build_unified_features(X_flat, ge, go, pca_f, W_eff, b_eff, extra_dy=0.0, extra_dx=0.0):
    imgs_sharp, imgs_blur = align_soft_sharp(X_flat, extra_dy=extra_dy, extra_dx=extra_dx)
    f_gab = extract_gabor_scattering(imgs_sharp, ge, go, ksize=7)  # 1824
    f_pca, f_cn = extract_pcanet_coates(imgs_sharp, pca_f, W_eff, b_eff, ksize=5)  # 3136, 4096
    f_hog4 = extract_hog_numpy(imgs_blur, cell=4, n_bins=9)  # 1296
    f_hog7 = extract_hog_numpy(imgs_sharp, cell=7, n_bins=9)  # 324 (3x3x36)
    # Concatenate balanced multi-paper features
    return np.hstack([
        0.70 * imgs_sharp.reshape(-1, 784),
        0.55 * f_gab,
        0.60 * f_pca,
        0.35 * f_cn,
        0.75 * f_hog4,
        0.65 * f_hog7,
    ]).astype(np.float32)


def train_resmlp_unbiased(Xtr, ytr, Xva, yva, width=640, activation="lrelu", epochs=35, seed=42):
    """Train NumPyResMLP with Mixup + Feature Noise + EMA and evaluate FINAL EMA weights (ZERO early-stopping bias!)."""
    model = NumPyResMLP(
        in_dim=Xtr.shape[1], width=width, bottleneck=256, activation=activation,
        drop_in=0.40, drop_res=0.35, drop_bot=0.25, weight_decay=5e-4, label_smoothing=0.05, ema_decay=0.992, seed=seed
    )
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        lr = 1.0e-4 + 0.5 * (1.8e-3 - 1.0e-4) * (1.0 + np.cos(np.pi * (ep - 1) / epochs))
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), 512):
            idx = perm[i : i + 512]
            bf = Xtr[idx]
            yt = model.make_targets(ytr[idx])
            if rng.random() < 0.6:
                lam = float(rng.beta(0.3, 0.3))
                p2 = rng.permutation(len(idx))
                bf = lam * bf + (1.0 - lam) * bf[p2]
                yt = lam * yt + (1.0 - lam) * yt[p2]
            # Mild Gaussian feature noise regularization
            bf = bf + rng.normal(0.0, 0.03, size=bf.shape).astype(np.float32)
            model.backward_and_step(model.forward(bf, training=True)[1], yt, lr)
        if ep in (1, 10, 20, 30, epochs):
            pv = model.predict_proba(Xva, use_ema=(ep >= 5))
            print(f"  [{activation:5s} w={width}] Ep {ep:2d}/{epochs} ({time.time()-t0:5.1f}s) | Val Acc (12k): {accuracy_score(yva, np.argmax(pv, axis=1)):.4f} | NLL: {compute_logloss(yva, pv):.4f}")
    p_final = model.predict_proba(Xva, use_ema=True)
    return model, p_final


def main():
    data_dir = resolve_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv")
    X_raw = train_df.drop("label", axis=1).values.astype(np.float32)
    y_raw = train_df["label"].values.astype(np.int64)

    # Strict Fold-0 (48,000 train / 12,000 val)
    idx_tr, idx_val = train_test_split(np.arange(len(y_raw)), test_size=0.20, random_state=SEED, stratify=y_raw)
    X_tr_raw, y_tr = X_raw[idx_tr], y_raw[idx_tr]
    X_val_raw, y_val = X_raw[idx_val], y_raw[idx_val]

    t0 = time.time()
    ge, go = make_gabor_pairs(ksize=7, n_orient=8)
    imgs_tr_sharp, _ = align_soft_sharp(X_tr_raw)
    pca_f, W_eff, b_eff = learn_pcanet_and_coates(imgs_tr_sharp, ksize=5, n_pca=16, n_dict=128, seed=SEED)
    print(f"Learned PCANet + Coates-Ng ZCA dictionary on train only in {time.time() - t0:.1f}s")

    t1 = time.time()
    X_tr_feat = build_unified_features(X_tr_raw, ge, go, pca_f, W_eff, b_eff)
    X_val_feat = build_unified_features(X_val_raw, ge, go, pca_f, W_eff, b_eff)
    print(f"Built unified features in {time.time() - t1:.1f}s | Shape: {X_tr_feat.shape}")

    # Standardize features strictly on train!
    scaler = StandardScaler(copy=False)
    X_tr_feat = scaler.fit_transform(X_tr_feat).astype(np.float32)
    X_val_feat = scaler.transform(X_val_feat).astype(np.float32)

    # 1. ELM(7000) benchmark on unified literature features
    t2 = time.time()
    elm = NumPyELM(7000, reg=500.0, activation="relu", seed=SEED).fit(X_tr_feat, y_tr)
    p_elm = softmax(elm.forward(X_val_feat) * 3.0)
    print(f"[ELM-7000 Unified] Val Acc (12k): {accuracy_score(y_val, np.argmax(p_elm, axis=1)):.4f} ({time.time()-t2:.1f}s)")

    # 2. ResMLP-A (LeakyReLU, w=640) & ResMLP-B (SiLU, w=640) — FINAL EMA weights!
    m1, p1 = train_resmlp_unbiased(X_tr_feat, y_tr, X_val_feat, y_val, width=640, activation="lrelu", epochs=35, seed=SEED)
    m2, p2 = train_resmlp_unbiased(X_tr_feat, y_tr, X_val_feat, y_val, width=640, activation="silu", epochs=35, seed=SEED + 77)

    # 3. Exact 5-View Image-Level Shift-TTA on Validation (shift image BEFORE feature extraction!)
    print("\nComputing 5-View Image-Level Shift-TTA on 12k Validation...")
    p1_tta = 0.40 * p1
    p2_tta = 0.40 * p2
    for dy, dx in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]:
        Xv_s = scaler.transform(build_unified_features(X_val_raw, ge, go, pca_f, W_eff, b_eff, extra_dy=dy, extra_dx=dx)).astype(np.float32)
        p1_tta += 0.15 * m1.predict_proba(Xv_s, use_ema=True)
        p2_tta += 0.15 * m2.predict_proba(Xv_s, use_ema=True)

    p_ens = 0.50 * p1_tta + 0.50 * p2_tta
    print("\n=== STRICT FOLD-0 RESULTS (12,000 VAL, ZERO EARLY-STOPPING BIAS) ===")
    print(f"ResMLP-A (LReLU) Single    : Acc={accuracy_score(y_val, np.argmax(p1, axis=1)):.4f} | NLL={compute_logloss(y_val, p1):.4f}")
    print(f"ResMLP-A (LReLU) 5-ShiftTTA: Acc={accuracy_score(y_val, np.argmax(p1_tta, axis=1)):.4f} | NLL={compute_logloss(y_val, p1_tta):.4f}")
    print(f"ResMLP-B (SiLU)  Single    : Acc={accuracy_score(y_val, np.argmax(p2, axis=1)):.4f} | NLL={compute_logloss(y_val, p2):.4f}")
    print(f"ResMLP-B (SiLU)  5-ShiftTTA: Acc={accuracy_score(y_val, np.argmax(p2_tta, axis=1)):.4f} | NLL={compute_logloss(y_val, p2_tta):.4f}")
    print(f"Dual-ResMLP + 5-ShiftTTA   : Acc={accuracy_score(y_val, np.argmax(p_ens, axis=1)):.4f} | NLL={compute_logloss(y_val, p_ens):.4f}")


if __name__ == "__main__":
    main()
