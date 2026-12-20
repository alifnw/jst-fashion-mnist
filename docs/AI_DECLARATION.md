# Deklarasi Penggunaan AI Generatif & Identitas Tim (CIF65318)

**Mata Kuliah:** Jaringan Saraf Tiruan (`CIF65318`) · FILKOM Universitas Brawijaya · Semester Ganjil 2026/2027  
**Nama Tim (Format NIM):** `245150200111066_245150200111072_245150207111065`  
**Nama Tim di Kaggle:** `0111066_0111072_7111065`

## Anggota Tim

| No | Nama Lengkap | NIM |
| :---: | :--- | :---: |
| 1 | **Alif Negifta Wibawaputra** | `245150200111066` |
| 2 | **Adidharma Dewabrata** | `245150200111072` |
| 3 | **Neval Pradipta Harimurti** | `245150207111065` |

---

## Deklarasi Penggunaan AI Generatif pada Inti Algoritma JST & Utilitas

Sesuai ketentuan tugas proyek **CIF65318** (*bagian inti algoritma JST — inisialisasi bobot, forward pass, perhitungan error/loss, perhitungan gradien, serta update bobot / backpropagation / aturan delta — wajib dideklarasikan apabila dibantu oleh AI generatif*), tim menyatakan secara transparan bahwa seluruh komponen berikut disusun dengan bantuan **AI Generatif** sebagai asisten penulisan & refaktorisasi kode, lalu **ditinjau, diuji kebenaran matematisnya (termasuk *numerical gradient check*), dijalankan, dan dipahami penuh oleh seluruh anggota tim**:

### 1. Inti Algoritma JST (Pure-NumPy)

| Kelas / Modul | Lokasi File | Bagian Inti JST yang Dibantu AI |
| :--- | :--- | :--- |
| `NumPyPerceptron` | [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb), [src/models.py](../src/models.py) | Inisialisasi bobot nol, *forward pass* linear ($XW + b$), prediksi *winner-take-all*, dan *mini-batch error-driven delta rule*. |
| `NumPyAdaline` | [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb), [src/models.py](../src/models.py) | Inisialisasi bobot Gaussian kecil, *forward pass*, perhitungan gradien MSE + regularisasi $L_2$, dan pembaruan bobot Widrow-Hoff LMS. |
| `NumPyLVQ` | [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb), [src/models.py](../src/models.py) | Inisialisasi prototipe per kelas, kompetisi jarak Euclidean kuadrat, serta aturan pembaruan `LVQ1` dan `LVQ2.1`. |
| `NumPyELM` & `MultiShift-ELM` | [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb), [src/models.py](../src/models.py), [scripts/exp_5fold_grandmaster.py](../scripts/exp_5fold_grandmaster.py) | Inisialisasi bobot proyeksi acak (He/Xavier), aktivasi tersembunyi (`ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`), serta *streaming normal equation* $(H^T H + \lambda I)^{-1} H^T Y$ (*Ridge Moore–Penrose*). |
| `NumPyMLP` | [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb), [src/models.py](../src/models.py) | Inisialisasi He/Xavier, *forward & backward pass* Batch Normalization analitis, *inverted dropout*, *label-smoothed cross-entropy*, propagasi balik gradien, dan optimizer `SGD` / `Adam` / `AdamW`. |
| `NumPyResMLP` & `NumPyWideMLPEMA` | [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb), [src/models.py](../src/models.py), [scripts/exp_5fold_grandmaster.py](../scripts/exp_5fold_grandmaster.py) | *Residual skip connections*, propagasi gradien cabang residual + *skip*, *Mixup loss*, `AdamW` (*decoupled weight decay*), dan *Exponential Moving Average* (`EMA`). |
| Eksperimen Riset Tambahan (`NumPyResCNN`, `NumPyConvMixerMLP`) | [scripts/exp_track2_numpy_cnn.py](../scripts/exp_track2_numpy_cnn.py), [scripts/exp_track2_convmixer.py](../scripts/exp_track2_convmixer.py) | Eksperimen riset mandiri di `scripts/`: *9-slice im2col/col2im*, *Spatial BatchNorm*, *MaxPool2x2*, `MixerBlock`, dan verifikasi gradien numerik. |

### 2. Utilitas Data, Rekayasa Fitur & Visualisasi (Diizinkan dengan Bantuan AI)
- Pemuatan & validasi integritas CSV, audit duplikat *MD5 row-hash*, *3×3 Gaussian denoising*, *sub-pixel bilinear Center-of-Mass alignment*, ekstraksi fitur *Sobel*, *HOG 4×4 & 7×7*, *ELM-LRF SVD orthogonal filters*, *2D Complex Gabor Scattering*, *PCANet*, *Coates-Ng ZCA Spherical K-Means* ([src/preprocessing.py](../src/preprocessing.py), [scripts/exp_5fold_grandmaster.py](../scripts/exp_5fold_grandmaster.py)).
- Pencatat *leaderboard* eksperimen, visualisasi `matplotlib`/`seaborn`, animasi GIF *inline*, dan skrip verifikasi `submission.csv`.

---

## Pernyataan Kepatuhan Aturan
1. **Tidak ada framework deep learning terlarang** (`PyTorch`, `TensorFlow`, `Keras`, `sklearn.neural_network`) maupun **model non-JST** (`SVM`, `KNN`, `Random Forest`, `XGBoost`).
2. **Tidak ada penggunaan dataset eksternal** — seluruh data latih, validasi, kamus *unsupervised* (`PCA`, `PCANet`, `ZCA`), dan prediksi uji berasal murni dari dataset kompetisi.
3. **Reproduksibilitas terjamin** melalui penetapan `SEED = 42` dan generator acak deterministik (`np.random.default_rng`).
