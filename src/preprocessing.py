"""
Pure-NumPy image denoising, alignment, Sobel, HOG, and ELM-LRF feature extractors.

Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
[DEKLARASI AI - CIF65318]: Fungsi utilitas praproses citra & ekstraksi fitur (Gaussian blur,
sub-pixel bilinear CoM alignment, Sobel, HOG 4x4, dan filter ortogonal SVD ELM-LRF) disusun
dengan bantuan AI Generatif dan telah diverifikasi oleh tim.
"""

import numpy as np


def gaussian_blur_3x3(imgs: np.ndarray) -> np.ndarray:
    """Apply a vectorized 3x3 Gaussian-weighted filter [1,2,1;2,4,2;1,2,1]/16."""
    pad = np.pad(imgs, ((0, 0), (1, 1), (1, 1)), mode="constant")
    return (
        pad[:, 0:28, 0:28]
        + 2.0 * pad[:, 0:28, 1:29]
        + pad[:, 0:28, 2:30]
        + 2.0 * pad[:, 1:29, 0:28]
        + 4.0 * pad[:, 1:29, 1:29]
        + 2.0 * pad[:, 1:29, 2:30]
        + pad[:, 2:30, 0:28]
        + 2.0 * pad[:, 2:30, 1:29]
        + pad[:, 2:30, 2:30]
    ) / 16.0


def shift_bilinear(imgs: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Sub-pixel 2D translation using pure-NumPy bilinear resampling with zero padding."""
    n = imgs.shape[0]
    yy, xx = np.meshgrid(np.arange(28, dtype=np.float32), np.arange(28, dtype=np.float32), indexing="ij")
    sy = yy[None, :, :] - dy[:, None, None]
    sx = xx[None, :, :] - dx[:, None, None]
    y0, x0 = np.floor(sy).astype(np.int32), np.floor(sx).astype(np.int32)
    wy, wx = sy - y0, sx - x0
    b_idx = np.arange(n)[:, None, None]

    def sample(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        valid = (iy >= 0) & (iy < 28) & (ix >= 0) & (ix < 28)
        return np.where(valid, imgs[b_idx, np.clip(iy, 0, 27), np.clip(ix, 0, 27)], 0.0)

    return (1.0 - wy) * ((1.0 - wx) * sample(y0, x0) + wx * sample(y0, x0 + 1)) + wy * (
        (1.0 - wx) * sample(y0 + 1, x0) + wx * sample(y0 + 1, x0 + 1)
    )


def preprocess_images(
    X_flat: np.ndarray, threshold: float = 20.0, blur: bool = True, bilinear: bool = True
) -> np.ndarray:
    """Denoise, Center-of-Mass align to (13.5, 13.5), and normalize to [0, 1]."""
    imgs = X_flat.reshape(-1, 28, 28).astype(np.float32)
    blurred = gaussian_blur_3x3(imgs)
    base = blurred if blur else imgs
    fg = np.maximum(blurred - threshold, 0.0)
    y_idx, x_idx = np.indices((28, 28), dtype=np.float32)
    mass = fg.sum(axis=(1, 2)) + 1e-6
    dy = np.clip(13.5 - (fg * y_idx).sum(axis=(1, 2)) / mass, -10.0, 10.0)
    dx = np.clip(13.5 - (fg * x_idx).sum(axis=(1, 2)) / mass, -10.0, 10.0)

    if bilinear:
        aligned = shift_bilinear(base, dy, dx)
    else:
        dy_i, dx_i = np.round(dy).astype(int), np.round(dx).astype(int)
        aligned = np.zeros_like(base)
        for i in range(len(base)):
            r0, r1 = max(0, dy_i[i]), min(28, 28 + dy_i[i])
            c0, c1 = max(0, dx_i[i]), min(28, 28 + dx_i[i])
            sr0, sr1 = max(0, -dy_i[i]), min(28, 28 - dy_i[i])
            sc0, sc1 = max(0, -dx_i[i]), min(28, 28 - dx_i[i])
            aligned[i, r0:r1, c0:c1] = base[i, sr0:sr1, sc0:sc1]

    return (aligned / 255.0).astype(np.float32)


def extract_sobel_xy(imgs: np.ndarray) -> tuple:
    """Compute Sobel edge magnitude and directional gradients (Gx, Gy)."""
    pad = np.pad(imgs, ((0, 0), (1, 1), (1, 1)), mode="constant")
    gx = (pad[:, 0:28, 2:30] + 2.0 * pad[:, 1:29, 2:30] + pad[:, 2:30, 2:30]) - (
        pad[:, 0:28, 0:28] + 2.0 * pad[:, 1:29, 0:28] + pad[:, 2:30, 0:28]
    )
    gy = (pad[:, 2:30, 0:28] + 2.0 * pad[:, 2:30, 1:29] + pad[:, 2:30, 2:30]) - (
        pad[:, 0:28, 0:28] + 2.0 * pad[:, 0:28, 1:29] + pad[:, 0:28, 2:30]
    )
    return np.sqrt(gx * gx + gy * gy + 1e-8).astype(np.float32), gx.astype(np.float32), gy.astype(np.float32)


def build_sobel_features(imgs: np.ndarray, sobel_weight: float = 0.35) -> np.ndarray:
    """Concatenate aligned intensities (784) with scaled Sobel magnitude (784)."""
    mag, _, _ = extract_sobel_xy(imgs)
    return np.hstack([imgs.reshape(-1, 784), sobel_weight * mag.reshape(-1, 784)]).astype(np.float32)


def extract_hog_numpy(imgs: np.ndarray, cell: int = 4, n_bins: int = 9, chunk_size: int = 4096) -> np.ndarray:
    """Pure-NumPy Histogram of Oriented Gradients (cell=4x4, 9 bins, 2x2 L2 block norm -> 1296-D)."""
    n_total = len(imgs)
    gh, gw = 28 // cell, 28 // cell
    out_chunks = []
    for start in range(0, n_total, chunk_size):
        b = imgs[start : start + chunk_size]
        n = len(b)
        pad = np.pad(b, ((0, 0), (1, 1), (1, 1)), mode="constant")
        gx = pad[:, 1:29, 2:30] - pad[:, 1:29, 0:28]
        gy = pad[:, 2:30, 1:29] - pad[:, 0:28, 1:29]
        mag = np.sqrt(gx * gx + gy * gy + 1e-8)
        ang = (np.arctan2(gy, gx) % np.pi) / np.pi * n_bins
        b0 = np.floor(ang).astype(np.int32) % n_bins
        b1 = (b0 + 1) % n_bins
        w1 = ang - np.floor(ang)
        w0 = 1.0 - w1

        m_c = mag.reshape(n, gh, cell, gw, cell).transpose(0, 1, 3, 2, 4).reshape(n, gh, gw, -1)
        b0_c = b0.reshape(n, gh, cell, gw, cell).transpose(0, 1, 3, 2, 4).reshape(n, gh, gw, -1)
        b1_c = b1.reshape(n, gh, cell, gw, cell).transpose(0, 1, 3, 2, 4).reshape(n, gh, gw, -1)
        w0_c = w0.reshape(n, gh, cell, gw, cell).transpose(0, 1, 3, 2, 4).reshape(n, gh, gw, -1)
        w1_c = w1.reshape(n, gh, cell, gw, cell).transpose(0, 1, 3, 2, 4).reshape(n, gh, gw, -1)

        hist = np.zeros((n, gh, gw, n_bins), dtype=np.float32)
        for bi in range(n_bins):
            hist[:, :, :, bi] = (m_c * w0_c * (b0_c == bi) + m_c * w1_c * (b1_c == bi)).sum(axis=-1)

        blocks = []
        for r in range(gh - 1):
            for c in range(gw - 1):
                blk = hist[:, r : r + 2, c : c + 2, :].reshape(n, -1)
                blk = blk / np.sqrt(np.sum(blk * blk, axis=1, keepdims=True) + 1e-4)
                blocks.append(blk)
        out_chunks.append(np.hstack(blocks).astype(np.float32))
    return np.vstack(out_chunks)


def build_hog_features(imgs: np.ndarray, hog_weight: float = 0.50) -> np.ndarray:
    """Concatenate aligned intensities (784) with scaled 4x4 HOG (1296)."""
    return np.hstack([imgs.reshape(-1, 784), hog_weight * extract_hog_numpy(imgs)]).astype(np.float32)


def make_orthogonal_filters(ksize: int, n_filters: int, seed: int = 42) -> np.ndarray:
    """Generate zero-mean SVD-orthogonalized local receptive field convolution filters."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(ksize * ksize, n_filters)).astype(np.float32)
    a -= a.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    filters = (u @ vt) if ksize * ksize >= n_filters else u.T[:n_filters].T
    if filters.shape[1] < n_filters:
        extra = rng.normal(0.0, 1.0, size=(ksize * ksize, n_filters - filters.shape[1])).astype(np.float32)
        extra -= extra.mean(axis=0, keepdims=True)
        extra /= np.linalg.norm(extra, axis=0, keepdims=True) + 1e-8
        filters = np.hstack([filters, extra])
    return filters.astype(np.float32)


def lrf_extract(imgs: np.ndarray, filters: np.ndarray, ksize: int, pool_size: int = 4, batch_size: int = 2048) -> np.ndarray:
    """Extract ELM-LRF local convolution + ReLU + spatial Max/Avg pooled feature maps."""
    n_total, c_out, pad = len(imgs), filters.shape[1], ksize // 2
    gh, gw = 28 // pool_size, 28 // pool_size
    chunks = []
    for i in range(0, n_total, batch_size):
        b = imgs[i : i + batch_size]
        bs = len(b)
        bp = np.pad(b, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(bp, (ksize, ksize), axis=(1, 2))
        z = (win.reshape(bs * 28 * 28, ksize * ksize) @ filters).reshape(bs, 28, 28, c_out)
        act = np.maximum(0.0, z).reshape(bs, gh, pool_size, gw, pool_size, c_out)
        chunks.append(np.concatenate([act.max(axis=(2, 4)), act.mean(axis=(2, 4))], axis=-1).reshape(bs, -1).astype(np.float32))
    return np.vstack(chunks)
