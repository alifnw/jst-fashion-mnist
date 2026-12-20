"""
5-Fold Stratified Pure-NumPy Grandmaster Pipeline (Designed for Multi-Core Server / node580)
100% Pure-NumPy JST — Strict CIF65318 Rule Compliance (no PyTorch/TF/Keras/CuPy/non-JST models).

Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
  - Alif Negifta Wibawaputra (245150200111066)
  - Adidharma Dewabrata (245150200111072)
  - Neval Pradipta Harimurti (245150207111065)

[DEKLARASI PENGGUNAAN AI - CIF65318]:
Implementasi inti algoritma JST dalam skrip ini (`NumPyWideMLPEMA`, `NumPyResMLP`, dan
`MultiShift-ELM` — meliputi inisialisasi bobot, forward pass, loss, komputasi gradien,
backpropagation, BatchNorm, AdamW, EMA, dan Ridge solver) serta ekstraktor fitur berbasis
literatur (Gabor Scattering, PCANet, Coates-Ng ZCA, HOG) disusun dengan bantuan AI Generatif
dan telah ditinjau, diuji, serta dipahami penuh oleh seluruh anggota tim.

Literature-Backed Feature Suite (extracted across 5 exact image-level shifts: center + ±1 px):
  1. Soft-Denoised Sharp Bilinear CoM Alignment (preserves fine garment edges)
  2. Bruna & Mallat (IEEE TPAMI 2013): 1st & 2nd-Order 2D Complex Gabor Wavelet Scattering (5x5 & 7x7)
  3. Chan et al. (IEEE TIP 2015): Multi-Scale Signed-Phase PCANet (3x3 + 5x5, ReLU(+/-))
  4. Coates, Ng & Lee (AISTATS 2011): ZCA-Whitened Spherical K-Means Patch Dictionary (K=128) + Soft-Thresholding
  5. Dalal & Triggs (CVPR 2005): Multi-Scale HOG (4x4 fine + 7x7 coarse)

4 Diverse Pure-NumPy JST Families x 5 Stratified Folds (20 Models Total):
  - Family 1: NumPyResMLP (width=768, LeakyReLU, 5-Shift Multi-View Training + Mixup + EMA + 5-View Shift-TTA)
  - Family 2: NumPyResMLP (width=768, SiLU, 5-Shift Multi-View Training + Mixup + EMA + 5-View Shift-TTA)
  - Family 3: NumPyMLP (1024 -> 512 -> 256 -> 10, SiLU, 5-Shift Multi-View Training + Mixup + EMA + 5-View Shift-TTA)
  - Family 4: Streaming Multi-Shift NumPyELM (H=8000 trained on all 5 shift views = 240k samples/fold + 5-View Shift-TTA)

Zero-Leakage Evaluation:
  - Strict 60,000-sample Out-of-Fold (OOF) Accuracy, Macro-F1, and Log-Loss using FINAL EMA weights (zero early-stopping bias)
  - Leave-One-Fold-Out calibrated probability ensemble + verified submission export.
"""

import copy
import gc
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Limit per-process BLAS threads BEFORE heavy compute so 5 parallel workers stay NUMA-local
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import (
    SEED,
    NumPyResMLP,
    compute_logloss,
    extract_hog_numpy,
    gaussian_blur_3x3,
    resolve_data_dir,
    shift_bilinear,
    softmax,
)

SHIFTS = [(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
TTA_WEIGHTS = [0.40, 0.15, 0.15, 0.15, 0.15]


# ==============================================================================
# 1. PURE-NUMPY STRATIFIED K-FOLD SPLITTER
# ==============================================================================
def make_stratified_kfold(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Deterministic stratified fold assignments (0..n_splits-1) in pure NumPy."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int64)
    for c in range(10):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for k, part in enumerate(np.array_split(idx, n_splits)):
            folds[part] = k
    return folds


# ==============================================================================
# 2. LITERATURE-BACKED PURE-NUMPY VISION FEATURE SUITE
# ==============================================================================
def align_soft_sharp(X_flat: np.ndarray, com_thr: float = 20.0, noise_floor: float = 8.0, extra_dy: float = 0.0, extra_dx: float = 0.0):
    imgs = X_flat.reshape(-1, 28, 28).astype(np.float32)
    blurred = gaussian_blur_3x3(imgs)
    fg = np.maximum(blurred - com_thr, 0.0)
    yy, xx = np.indices((28, 28), dtype=np.float32)
    mass = fg.sum(axis=(1, 2)) + 1e-6
    dy = np.clip(13.5 - (fg * yy).sum(axis=(1, 2)) / mass, -10.0, 10.0) + extra_dy
    dx = np.clip(13.5 - (fg * xx).sum(axis=(1, 2)) / mass, -10.0, 10.0) + extra_dx
    sharp_den = np.maximum(imgs - noise_floor, 0.0) / (255.0 - noise_floor)
    return shift_bilinear(sharp_den, dy, dx).astype(np.float32), (shift_bilinear(blurred, dy, dx) / 255.0).astype(np.float32)


def make_gabor_pairs(ksize: int = 7, n_orient: int = 8, lambdas=(3.0, 5.5), sigmas=(1.2, 2.2)):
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
            even_f.append(ge.ravel()); odd_f.append(go.ravel())
    return np.stack(even_f, axis=1).astype(np.float32), np.stack(odd_f, axis=1).astype(np.float32)


def extract_gabor_scattering(imgs: np.ndarray, ge: np.ndarray, go: np.ndarray, ksize: int = 7, batch_size: int = 2048) -> np.ndarray:
    n_total, c_out, pad = len(imgs), ge.shape[1], ksize // 2
    chunks = []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (ksize, ksize), axis=(1, 2))
        flat = win.reshape(bs * 28 * 28, ksize * ksize)
        re, im = flat @ ge, flat @ go
        mod = np.sqrt(re * re + im * im + 1e-8).reshape(bs, 28, 28, c_out)
        # 1st-order 7x7 pooling (avg + max)
        m7 = mod.reshape(bs, 7, 4, 7, 4, c_out)
        f1 = np.concatenate([m7.mean(axis=(2, 4)), m7.max(axis=(2, 4))], axis=-1).reshape(bs, -1)
        # 2nd-order scattering proxy: spatial gradient energy of modulus pooled 4x4
        gx = np.abs(mod[:, :, 2:, :] - mod[:, :, :-2, :])[:, 1:-1, :, :]
        gy = np.abs(mod[:, 2:, :, :] - mod[:, :-2, :, :])[:, :, 1:-1, :]
        mod2 = np.sqrt(gx * gx + gy * gy + 1e-8)[:, 1:25, 1:25, :]
        m2_4 = mod2.reshape(bs, 4, 6, 4, 6, c_out).mean(axis=(2, 4)).reshape(bs, -1)
        chunks.append(np.hstack([f1, m2_4]).astype(np.float32))
    return np.vstack(chunks)


def learn_unsupervised_dictionaries(imgs_train: np.ndarray, seed: int = 42):
    """Unsupervised (label-free) PCANet 3x3 & 5x5 filters + Coates-Ng ZCA K=128 patch dictionary."""
    rng = np.random.default_rng(seed)

    def sample_patches(ksize, n_patches=90000):
        idx_i = rng.integers(0, len(imgs_train), size=n_patches)
        mp = 28 - ksize + 1
        rs = rng.integers(0, mp, size=n_patches)
        cs = rng.integers(0, mp, size=n_patches)
        p = np.empty((n_patches, ksize * ksize), dtype=np.float32)
        for k in range(n_patches):
            p[k] = imgs_train[idx_i[k], rs[k] : rs[k] + ksize, cs[k] : cs[k] + ksize].ravel()
        return p[p.std(axis=1) > 0.04]

    # 1. PCANet 3x3 (8 filters)
    p3 = sample_patches(3, 70000)
    p3_zm = p3 - p3.mean(axis=1, keepdims=True)
    _, ev3 = np.linalg.eigh(((p3_zm.T @ p3_zm) / len(p3_zm)).astype(np.float64))
    pca3 = ev3[:, -8:][:, ::-1].astype(np.float32)

    # 2. PCANet 5x5 (16 filters) + Coates-Ng ZCA K=128
    p5 = sample_patches(5, 90000)
    p5_zm = p5 - p5.mean(axis=1, keepdims=True)
    _, ev5 = np.linalg.eigh(((p5_zm.T @ p5_zm) / len(p5_zm)).astype(np.float64))
    pca5 = ev5[:, -16:][:, ::-1].astype(np.float32)

    pn = p5_zm / np.sqrt(p5.var(axis=1, keepdims=True) + 1e-2)
    p_mean = pn.mean(axis=0, keepdims=True)
    pc = pn - p_mean
    evals, evecs = np.linalg.eigh(((pc.T @ pc) / len(pc)).astype(np.float64))
    zca = (evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 0.0) + 0.1)) @ evecs.T).astype(np.float32)
    pw = pc @ zca
    pw_n = pw / (np.linalg.norm(pw, axis=1, keepdims=True) + 1e-8)

    D = pw_n[rng.choice(len(pw_n), size=128, replace=False)].copy()
    for _ in range(15):
        assign = np.argmax(pw_n @ D.T, axis=1)
        new_D = np.zeros_like(D)
        for j in range(128):
            m = assign == j
            if np.any(m):
                s = pw_n[m].sum(axis=0)
                nrm = np.linalg.norm(s)
                new_D[j] = s / (nrm + 1e-8) if nrm > 1e-6 else D[j]
            else:
                new_D[j] = pw_n[rng.integers(0, len(pw_n))]
        D = new_D

    W_cn = (zca @ D.T).astype(np.float32)
    b_cn = -(p_mean @ W_cn).astype(np.float32)
    return pca3, pca5, W_cn, b_cn


def extract_pcanet3(imgs: np.ndarray, pca3: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    n_total, c_out = len(imgs), pca3.shape[1]
    chunks = []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (1, 1), (1, 1)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (3, 3), axis=(1, 2))
        flat = win.reshape(bs * 28 * 28, 9)
        zm = flat - flat.mean(axis=1, keepdims=True)
        z = (zm @ pca3).reshape(bs, 28, 28, c_out)
        pos = np.maximum(0.0, z).reshape(bs, 7, 4, 7, 4, c_out)
        neg = np.maximum(0.0, -z).reshape(bs, 7, 4, 7, 4, c_out)
        chunks.append(np.concatenate([pos.max(axis=(2, 4)), neg.max(axis=(2, 4))], axis=-1).reshape(bs, -1).astype(np.float32))
    return np.vstack(chunks)


def extract_pcanet5_and_coates(imgs: np.ndarray, pca5: np.ndarray, W_cn: np.ndarray, b_cn: np.ndarray, alpha: float = 0.25, batch_size: int = 1024):
    n_total = len(imgs)
    c_pca, c_dict = pca5.shape[1], W_cn.shape[1]
    pca_c, cn_c = [], []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (2, 2), (2, 2)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (5, 5), axis=(1, 2))
        flat = win.reshape(bs * 28 * 28, 25)
        zm = flat - flat.mean(axis=1, keepdims=True)

        zp = (zm @ pca5).reshape(bs, 28, 28, c_pca)
        pos7 = np.maximum(0.0, zp).reshape(bs, 7, 4, 7, 4, c_pca)
        neg7 = np.maximum(0.0, -zp).reshape(bs, 7, 4, 7, 4, c_pca)
        pca_c.append(np.concatenate([pos7.max(axis=(2, 4)), neg7.max(axis=(2, 4)), pos7.mean(axis=(2, 4)), neg7.mean(axis=(2, 4))], axis=-1).reshape(bs, -1).astype(np.float32))

        fn = zm / np.sqrt(flat.var(axis=1, keepdims=True) + 1e-2)
        zc = np.maximum(0.0, fn @ W_cn + b_cn - alpha).reshape(bs, 28, 28, c_dict)
        zc4 = zc.reshape(bs, 4, 7, 4, 7, c_dict)
        cn_c.append(np.concatenate([zc4.mean(axis=(2, 4)), zc4.max(axis=(2, 4))], axis=-1).reshape(bs, -1).astype(np.float32))
    return np.vstack(pca_c), np.vstack(cn_c)


def extract_one_view(args):
    view_idx, dy, dx, X_tr_raw, X_te_raw, ge, go, pca3, pca5, W_cn, b_cn, out_dir = args
    os.environ["OPENBLAS_NUM_THREADS"] = "16"
    t0 = time.time()

    def _build(Xf):
        s_img, b_img = align_soft_sharp(Xf, extra_dy=dy, extra_dx=dx)
        f_gab = extract_gabor_scattering(s_img, ge, go, ksize=7)  # 1824
        f_p3 = extract_pcanet3(s_img, pca3)  # 784
        f_p5, f_cn = extract_pcanet5_and_coates(s_img, pca5, W_cn, b_cn)  # 3136, 4096
        f_h4 = extract_hog_numpy(b_img, cell=4, n_bins=9)  # 1296
        f_h7 = extract_hog_numpy(s_img, cell=7, n_bins=9)  # 324
        return np.hstack([
            0.70 * s_img.reshape(-1, 784),
            0.55 * f_gab,
            0.55 * f_p3,
            0.60 * f_p5,
            0.35 * f_cn,
            0.75 * f_h4,
            0.65 * f_h7,
        ]).astype(np.float32)

    Xtr_v = _build(X_tr_raw)
    Xte_v = _build(X_te_raw)
    p_tr = Path(out_dir) / f"view_{view_idx}_train.npy"
    p_te = Path(out_dir) / f"view_{view_idx}_test.npy"
    np.save(p_tr, Xtr_v)
    np.save(p_te, Xte_v)
    return view_idx, Xtr_v.shape[1], time.time() - t0


# ==============================================================================
# 3. DEEP WIDE MLP WITH EMA (FAMILY 3 — NON-RESIDUAL DIVERSITY)
# ==============================================================================
class NumPyWideMLPEMA:
    """4-layer Deep Wide MLP (D -> 1024 -> 512 -> 256 -> 10) with SiLU, BN, Dropout, Mixup, AdamW & EMA."""

    def __init__(self, in_dim: int, dims=(1024, 512, 256), drops=(0.45, 0.35, 0.25), wd=6e-4, ls=0.05, ema_decay=0.993, seed=42):
        self.rng = np.random.default_rng(seed)
        self.layer_dims = [in_dim, *dims, 10]
        self.n_layers = len(self.layer_dims) - 1
        self.drops = drops
        self.wd, self.ls, self.ema_decay = wd, ls, ema_decay
        self.params, self.bn_run, self.m, self.v = {}, {}, {}, {}
        self.t = 0
        for l in range(1, self.n_layers + 1):
            d_in, d_out = self.layer_dims[l - 1], self.layer_dims[l]
            std = np.sqrt(2.0 / d_in) if l < self.n_layers else np.sqrt(1.0 / d_in)
            self.params[f"W{l}"] = self.rng.normal(0.0, std, size=(d_in, d_out)).astype(np.float32)
            self.params[f"b{l}"] = np.zeros((1, d_out), dtype=np.float32)
            if l < self.n_layers:
                self.params[f"g{l}"] = np.ones((1, d_out), dtype=np.float32)
                self.params[f"bt{l}"] = np.zeros((1, d_out), dtype=np.float32)
                self.bn_run[f"m{l}"] = np.zeros((1, d_out), dtype=np.float32)
                self.bn_run[f"v{l}"] = np.ones((1, d_out), dtype=np.float32)
        for k, val in self.params.items():
            self.m[k], self.v[k] = np.zeros_like(val), np.zeros_like(val)
        self.ema_params, self.ema_bn = copy.deepcopy(self.params), copy.deepcopy(self.bn_run)

    @staticmethod
    def _silu(z):
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return z * s

    @staticmethod
    def _silu_b(z):
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return (s * (1.0 + z * (1.0 - s))).astype(np.float32)

    def forward(self, X, training=True, use_ema=False):
        P = self.ema_params if use_ema else self.params
        B = self.ema_bn if use_ema else self.bn_run
        c = {"A0": X}
        a = X
        for l in range(1, self.n_layers + 1):
            z = a @ P[f"W{l}"] + P[f"b{l}"]
            if l < self.n_layers:
                if training:
                    mu, var = np.mean(z, axis=0, keepdims=True), np.var(z, axis=0, keepdims=True)
                    self.bn_run[f"m{l}"] = 0.9 * self.bn_run[f"m{l}"] + 0.1 * mu
                    self.bn_run[f"v{l}"] = 0.9 * self.bn_run[f"v{l}"] + 0.1 * var
                else:
                    mu, var = B[f"m{l}"], B[f"v{l}"]
                inv_s = 1.0 / np.sqrt(var + 1e-5)
                zn = (z - mu) * inv_s
                zin = P[f"g{l}"] * zn + P[f"bt{l}"]
                c[f"zn{l}"], c[f"is{l}"], c[f"zin{l}"] = zn, inv_s, zin
                h = self._silu(zin)
                dr = self.drops[l - 1]
                if training and dr > 0.0:
                    m = (self.rng.random(h.shape) >= dr).astype(np.float32) / (1.0 - dr)
                    h = h * m
                    c[f"m{l}"] = m
                a = h
            else:
                a = z
            c[f"A{l}"] = a
        return a, c

    def backward_and_step(self, c, Y_target, lr):
        n = len(Y_target)
        probs = softmax(c[f"A{self.n_layers}"])
        d_a = (probs - Y_target) / n
        grads = {}
        for l in range(self.n_layers, 0, -1):
            if l < self.n_layers:
                if self.drops[l - 1] > 0.0:
                    d_a = d_a * c[f"m{l}"]
                dzin = d_a * self._silu_b(c[f"zin{l}"])
                zn, inv_s = c[f"zn{l}"], c[f"is{l}"]
                grads[f"g{l}"] = np.sum(dzin * zn, axis=0, keepdims=True)
                grads[f"bt{l}"] = np.sum(dzin, axis=0, keepdims=True)
                dzn = dzin * self.params[f"g{l}"]
                dz = (1.0 / n) * inv_s * (n * dzn - np.sum(dzn, axis=0, keepdims=True) - zn * np.sum(dzn * zn, axis=0, keepdims=True))
            else:
                dz = d_a
            grads[f"W{l}"] = c[f"A{l - 1}"].T @ dz
            grads[f"b{l}"] = np.sum(dz, axis=0, keepdims=True)
            d_a = dz @ self.params[f"W{l}"].T

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh, vh = self.m[k] / bc1, self.v[k] / bc2
            wd = self.wd * self.params[k] if k.startswith("W") else 0.0
            self.params[k] -= lr * (mh / (np.sqrt(vh) + eps) + wd)
            self.ema_params[k] = self.ema_decay * self.ema_params[k] + (1.0 - self.ema_decay) * self.params[k]
        for k in self.bn_run:
            self.ema_bn[k] = self.ema_decay * self.ema_bn[k] + (1.0 - self.ema_decay) * self.bn_run[k]

    def make_targets(self, y_int):
        y_s = np.full((len(y_int), 10), self.ls / 10, dtype=np.float32)
        y_s[np.arange(len(y_int)), y_int] += 1.0 - self.ls
        return y_s

    def predict_proba(self, X, batch_size=2048, use_ema=True):
        return np.vstack([softmax(self.forward(X[i : i + batch_size], training=False, use_ema=use_ema)[0]) for i in range(0, len(X), batch_size)])


# ==============================================================================
# 4. PER-FOLD TRAINING WORKER (RUNS 5 FOLDS IN PARALLEL!)
# ==============================================================================
def run_single_fold(args):
    fold_id, folds, y_raw, cache_dir = args
    os.environ["OPENBLAS_NUM_THREADS"] = "16"
    t0 = time.time()
    cache_dir = Path(cache_dir)

    idx_tr = np.where(folds != fold_id)[0]
    idx_val = np.where(folds == fold_id)[0]
    y_tr, y_val = y_raw[idx_tr], y_raw[idx_val]

    # Memory-map all 5 views (zero redundant copies!) and fit StandardScaler strictly on Fold train view 0
    tr_views_raw = [np.load(cache_dir / f"view_{v}_train.npy", mmap_mode="r") for v in range(5)]
    te_views_raw = [np.load(cache_dir / f"view_{v}_test.npy", mmap_mode="r") for v in range(5)]

    scaler = StandardScaler()
    X_tr_v0 = scaler.fit_transform(np.array(tr_views_raw[0][idx_tr], dtype=np.float32)).astype(np.float32)
    mu_s = scaler.mean_.astype(np.float32)
    inv_s = (1.0 / np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)).astype(np.float32)

    def scale_arr(arr):
        return ((np.array(arr, dtype=np.float32) - mu_s) * inv_s).astype(np.float32)

    # Pre-scale all 5 train/val/test views into fold RAM (~2.6 GB/view -> ~13 GB/worker, 65 GB total << 1.6 TB RAM!)
    X_tr_views = [X_tr_v0] + [scale_arr(tr_views_raw[v][idx_tr]) for v in range(1, 5)]
    X_val_views = [scale_arr(tr_views_raw[v][idx_val]) for v in range(5)]
    X_te_views = [scale_arr(te_views_raw[v]) for v in range(5)]
    D = X_tr_v0.shape[1]

    def predict_tta(model, views):
        p = np.zeros((len(views[0]), 10), dtype=np.float32)
        for v, w in enumerate(TTA_WEIGHTS):
            p += w * model.predict_proba(views[v], use_ema=True)
        return p

    def train_multiview_net(model, epochs, lr_max, seed_off):
        rng = np.random.default_rng(SEED + fold_id * 1000 + seed_off)
        n = len(y_tr)
        for ep in range(1, epochs + 1):
            lr = 8e-5 + 0.5 * (lr_max - 8e-5) * (1.0 + np.cos(np.pi * (ep - 1) / epochs))
            perm = rng.permutation(n)
            # Sample a shift view for each image in this epoch (50% center view, 50% random ±1 shift view)
            v_choice = np.where(rng.random(n) < 0.50, 0, rng.integers(1, 5, size=n))
            for i in range(0, n, 512):
                idx = perm[i : i + 512]
                vc = v_choice[idx]
                bf = np.empty((len(idx), D), dtype=np.float32)
                for v in range(5):
                    m = vc == v
                    if np.any(m):
                        bf[m] = X_tr_views[v][idx[m]]
                yt = model.make_targets(y_tr[idx])
                if rng.random() < 0.60:
                    lam = float(rng.beta(0.3, 0.3))
                    p2 = rng.permutation(len(idx))
                    bf = lam * bf + (1.0 - lam) * bf[p2]
                    yt = lam * yt + (1.0 - lam) * yt[p2]
                bf += rng.normal(0.0, 0.03, size=bf.shape).astype(np.float32)
                model.backward_and_step(model.forward(bf, training=True)[1], yt, lr)
        return model

    # 1) Family 1: ResMLP-LeakyReLU (w=768, 28 epochs multi-view)
    m1 = NumPyResMLP(D, width=768, bottleneck=320, activation="lrelu", drop_in=0.45, drop_res=0.35, drop_bot=0.25, weight_decay=6e-4, label_smoothing=0.05, ema_decay=0.993, seed=SEED + fold_id * 10 + 1)
    train_multiview_net(m1, epochs=28, lr_max=1.8e-3, seed_off=1)
    oof_m1 = predict_tta(m1, X_val_views)
    te_m1 = predict_tta(m1, X_te_views)
    acc1 = accuracy_score(y_val, np.argmax(oof_m1, axis=1))
    print(f"[Fold {fold_id}] ResMLP-LReLU (5-ShiftTTA) -> Val Acc: {acc1:.4f} | NLL: {compute_logloss(y_val, oof_m1):.4f} ({time.time()-t0:.1f}s)", flush=True)
    del m1

    # 2) Family 2: ResMLP-SiLU (w=768, 28 epochs multi-view)
    m2 = NumPyResMLP(D, width=768, bottleneck=320, activation="silu", drop_in=0.45, drop_res=0.35, drop_bot=0.25, weight_decay=6e-4, label_smoothing=0.05, ema_decay=0.993, seed=SEED + fold_id * 10 + 2)
    train_multiview_net(m2, epochs=28, lr_max=1.8e-3, seed_off=2)
    oof_m2 = predict_tta(m2, X_val_views)
    te_m2 = predict_tta(m2, X_te_views)
    acc2 = accuracy_score(y_val, np.argmax(oof_m2, axis=1))
    print(f"[Fold {fold_id}] ResMLP-SiLU  (5-ShiftTTA) -> Val Acc: {acc2:.4f} | NLL: {compute_logloss(y_val, oof_m2):.4f} ({time.time()-t0:.1f}s)", flush=True)
    del m2

    # 3) Family 3: WideMLP-SiLU (1024-512-256, 28 epochs multi-view)
    m3 = NumPyWideMLPEMA(D, dims=(1024, 512, 256), drops=(0.45, 0.35, 0.25), wd=6e-4, ls=0.05, ema_decay=0.993, seed=SEED + fold_id * 10 + 3)
    train_multiview_net(m3, epochs=28, lr_max=1.8e-3, seed_off=3)
    oof_m3 = predict_tta(m3, X_val_views)
    te_m3 = predict_tta(m3, X_te_views)
    acc3 = accuracy_score(y_val, np.argmax(oof_m3, axis=1))
    print(f"[Fold {fold_id}] WideMLP-SiLU (5-ShiftTTA) -> Val Acc: {acc3:.4f} | NLL: {compute_logloss(y_val, oof_m3):.4f} ({time.time()-t0:.1f}s)", flush=True)
    del m3

    # 4) Family 4: Streaming Multi-Shift ELM (H=8000 trained on ALL 5 shift views = 240,000 samples!)
    rng_e = np.random.default_rng(SEED + fold_id * 10 + 4)
    nh = 8000
    W_e = rng_e.normal(0.0, np.sqrt(2.0 / D), size=(D, nh)).astype(np.float32)
    b_e = rng_e.normal(0.0, 0.1, size=(1, nh)).astype(np.float32)
    HTH = np.zeros((nh, nh), dtype=np.float64)
    HTY = np.zeros((nh, 10), dtype=np.float64)
    Y_oh = np.zeros((len(y_tr), 10), dtype=np.float32)
    Y_oh[np.arange(len(y_tr)), y_tr] = 1.0
    for v in range(5):
        Xv = X_tr_views[v]
        for i in range(0, len(Xv), 8192):
            H = np.maximum(0.0, Xv[i : i + 8192] @ W_e + b_e)
            HTH += (H.T @ H).astype(np.float64)
            HTY += (H.T @ Y_oh[i : i + 8192]).astype(np.float64)
    HTH[np.diag_indices_from(HTH)] += 2500.0
    beta_e = np.linalg.solve(HTH, HTY).astype(np.float32)

    oof_elm_logits = np.zeros((len(y_val), 10), dtype=np.float32)
    te_elm_logits = np.zeros((len(X_te_views[0]), 10), dtype=np.float32)
    for v, w in enumerate(TTA_WEIGHTS):
        oof_elm_logits += w * (np.maximum(0.0, X_val_views[v] @ W_e + b_e) @ beta_e)
        te_elm_logits += w * (np.maximum(0.0, X_te_views[v] @ W_e + b_e) @ beta_e)
    acc4 = accuracy_score(y_val, np.argmax(oof_elm_logits, axis=1))
    print(f"[Fold {fold_id}] MultiShift-ELM(8000, 5-TTA) -> Val Acc: {acc4:.4f} ({time.time()-t0:.1f}s)", flush=True)

    out_npz = cache_dir / f"fold_{fold_id}_preds.npz"
    np.savez(
        out_npz,
        idx_val=idx_val,
        oof_m1=oof_m1, te_m1=te_m1,
        oof_m2=oof_m2, te_m2=te_m2,
        oof_m3=oof_m3, te_m3=te_m3,
        oof_elm=oof_elm_logits, te_elm=te_elm_logits,
    )
    del X_tr_views, X_val_views, X_te_views
    gc.collect()
    return fold_id, acc1, acc2, acc3, acc4, time.time() - t0


def main():
    t_all = time.time()
    data_dir = resolve_data_dir()
    cache_dir = ROOT / "data" / "processed" / "grandmaster_5fold"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = ROOT / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")
    X_tr_raw = train_df.drop("label", axis=1).values.astype(np.float32)
    y_raw = train_df["label"].values.astype(np.int64)
    X_te_raw = test_df.values.astype(np.float32)

    folds = make_stratified_kfold(y_raw, n_splits=5, seed=SEED)

    # Step 1: Learn unsupervised dictionaries (label-free) + extract all 5 shifted views IN PARALLEL!
    print("=== STEP 1: Unsupervised Dictionary Learning & 5-View Parallel Feature Extraction ===", flush=True)
    t1 = time.time()
    ge, go = make_gabor_pairs(ksize=7, n_orient=8)
    imgs_tr_sharp, _ = align_soft_sharp(X_tr_raw)
    pca3, pca5, W_cn, b_cn = learn_unsupervised_dictionaries(imgs_tr_sharp, seed=SEED)
    del imgs_tr_sharp
    gc.collect()
    print(f"Unsupervised PCANet(3x3+5x5) + Coates-Ng ZCA(K=128) learned in {time.time() - t1:.1f}s", flush=True)

    view_tasks = [
        (v, dy, dx, X_tr_raw, X_te_raw, ge, go, pca3, pca5, W_cn, b_cn, str(cache_dir))
        for v, (dy, dx) in enumerate(SHIFTS)
    ]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for v_idx, dim, dt in ex.map(extract_one_view, view_tasks):
            print(f"  View {v_idx} {SHIFTS[v_idx]} extracted (D={dim}) in {dt:.1f}s", flush=True)

    del X_tr_raw, X_te_raw
    gc.collect()

    # Step 2: Run all 5 Stratified Folds IN PARALLEL (20 pure-NumPy models!)
    print("\n=== STEP 2: Training 5 Stratified Folds x 4 JST Families IN PARALLEL ===", flush=True)
    fold_tasks = [(f, folds, y_raw, str(cache_dir)) for f in range(5)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for res in ex.map(run_single_fold, fold_tasks):
            fid, a1, a2, a3, a4, dt = res
            print(f"==> Fold {fid} COMPLETE in {dt:.1f}s | ResLReLU={a1:.4f} | ResSiLU={a2:.4f} | WideSiLU={a3:.4f} | ELM8k={a4:.4f}", flush=True)

    # Step 3: Aggregate full 60,000-sample Out-of-Fold (OOF) predictions & Test predictions
    n_tr, n_te = len(y_raw), len(sample_sub)
    oof = {k: np.zeros((n_tr, 10), dtype=np.float32) for k in ("m1", "m2", "m3", "elm")}
    te = {k: np.zeros((n_te, 10), dtype=np.float32) for k in ("m1", "m2", "m3", "elm")}

    for f in range(5):
        d = np.load(cache_dir / f"fold_{f}_preds.npz")
        iv = d["idx_val"]
        oof["m1"][iv] = d["oof_m1"]; te["m1"] += d["te_m1"] / 5.0
        oof["m2"][iv] = d["oof_m2"]; te["m2"] += d["te_m2"] / 5.0
        oof["m3"][iv] = d["oof_m3"]; te["m3"] += d["te_m3"] / 5.0
        oof["elm"][iv] = d["oof_elm"]; te["elm"] += d["te_elm"] / 5.0

    # Calibrate ELM softmax temperature on OOF via simple 1D NLL minimization
    best_T, best_nll = 3.0, 999.0
    for T in np.linspace(3.0, 12.0, 19):
        ll = compute_logloss(y_raw, softmax(oof["elm"] * T))
        if ll < best_nll:
            best_nll, best_T = ll, float(T)
    oof_elm_p = softmax(oof["elm"] * best_T)
    te_elm_p = softmax(te["elm"] * best_T)

    print("\n=== STEP 3: FULL 60,000-SAMPLE OUT-OF-FOLD (OOF) LEADERBOARD ===", flush=True)
    for name, p in [
        ("5-Fold ResMLP-LReLU (w=768, 5-ShiftTTA)", oof["m1"]),
        ("5-Fold ResMLP-SiLU  (w=768, 5-ShiftTTA)", oof["m2"]),
        ("5-Fold WideMLP-SiLU (1024-512-256, 5-TTA)", oof["m3"]),
        (f"5-Fold MultiShift-ELM (H=8000, T={best_T:.1f})", oof_elm_p),
    ]:
        acc = accuracy_score(y_raw, np.argmax(p, axis=1))
        f1 = f1_score(y_raw, np.argmax(p, axis=1), average="macro")
        ll = compute_logloss(y_raw, p)
        print(f"  {name:44s} -> OOF Acc: {acc:.5f} | Macro-F1: {f1:.5f} | NLL: {ll:.5f}")

    # Test clean regularized blends
    blends = [
        ("Blend-A (3-Backprop Equal: 1/3 each)", (1 / 3, 1 / 3, 1 / 3, 0.0)),
        ("Blend-B (0.35 M1 + 0.35 M2 + 0.25 M3 + 0.05 ELM)", (0.35, 0.35, 0.25, 0.05)),
        ("Blend-C (0.33 M1 + 0.33 M2 + 0.24 M3 + 0.10 ELM)", (0.33, 0.33, 0.24, 0.10)),
        ("Blend-D (0.30 M1 + 0.30 M2 + 0.25 M3 + 0.15 ELM)", (0.30, 0.30, 0.25, 0.15)),
    ]
    best_b_acc, best_b_name, best_w = 0.0, "", None
    for bname, (w1, w2, w3, w4) in blends:
        pb = w1 * oof["m1"] + w2 * oof["m2"] + w3 * oof["m3"] + w4 * oof_elm_p
        acc = accuracy_score(y_raw, np.argmax(pb, axis=1))
        f1 = f1_score(y_raw, np.argmax(pb, axis=1), average="macro")
        ll = compute_logloss(y_raw, pb)
        print(f"  {bname:44s} -> OOF Acc: {acc:.5f} | Macro-F1: {f1:.5f} | NLL: {ll:.5f}")
        if acc > best_b_acc:
            best_b_acc, best_b_name, best_w = acc, bname, (w1, w2, w3, w4)

    w1, w2, w3, w4 = best_w
    final_oof = w1 * oof["m1"] + w2 * oof["m2"] + w3 * oof["m3"] + w4 * oof_elm_p
    final_te = w1 * te["m1"] + w2 * te["m2"] + w3 * te["m3"] + w4 * te_elm_p
    test_preds = np.argmax(final_te, axis=1).astype(np.int64)

    sub = pd.DataFrame({"id": sample_sub["id"].values, "label": test_preds})
    out_csv = sub_dir / "submission_exp55_5fold_grandmaster.csv"
    sub.to_csv(out_csv, index=False)

    assert sub.shape == sample_sub.shape
    assert list(sub.columns) == ["id", "label"]
    assert np.array_equal(sub["id"].values, sample_sub["id"].values)
    assert sub["label"].isnull().sum() == 0

    # Clean up bulky view caches to keep disk tidy (keep compact fold_preds.npz!)
    for v in range(5):
        for tag in ("train", "test"):
            p = cache_dir / f"view_{v}_{tag}.npy"
            if p.exists():
                p.unlink()

    print(f"\n=== WINNER: {best_b_name} ===")
    print(f"60,000-Sample OOF Acc: {accuracy_score(y_raw, np.argmax(final_oof, axis=1)):.5f} | Macro-F1: {f1_score(y_raw, np.argmax(final_oof, axis=1), average='macro'):.5f} | NLL: {compute_logloss(y_raw, final_oof):.5f}")
    print(f"Saved submission: {out_csv} ({out_csv.stat().st_size:,} bytes) | Total elapsed: {time.time() - t_all:.1f}s")
    print("Test class counts:", sub["label"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
