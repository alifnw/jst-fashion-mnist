# Experiment & Submission History Log

**Tim:** `245150200111066_245150200111072_245150207111065` (Kaggle: `0111066_0111072_7111065`)  
**Anggota:** Alif Negifta Wibawaputra (`245150200111066`), Adidharma Dewabrata (`245150200111072`), Neval Pradipta Harimurti (`245150207111065`)  
**Proyek:** Klasifikasi Fashion-MNIST Terdegradasi (*Pure-NumPy JST*, CIF65318 · FILKOM UB)  
**Protokol Validasi:** Stratified 90/10 Hold-Out (`54.000` train / `6.000` val, `EXP-01..54`) & Stratified 5-Fold OOF CV (`60.000` sampel, `EXP-55`) · `SEED = 42`  
**Sumber Terukur:** [notebooks/JST_Fashion_MNIST_Competition.ipynb](../notebooks/JST_Fashion_MNIST_Competition.ipynb) · [Deklarasi AI](AI_DECLARATION.md)

---

## 1. Riwayat Submission (`submissions/`)

| Sub-ID | File Submission | Model / Experiment ID | Fitur | CV / Val Acc | Val Macro-F1 | Val Log-Loss (NLL) | Public LB (30%) | Distribusi Kelas Test (Min–Max) | Catatan |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `SUB-01` | *(Diperbarui oleh SUB-02)* | `MLP-Backprop (5-View Shift-TTA)` *(notebook v1)* | `Aligned+Sobel (1568)` | `0.8990` *(10% val)* | `0.8985` | — | — | `883–1,057` | Baseline awal MLP-Sobel sebelum upgrade `HOG + ELM-LRF + ResMLP` |
| `SUB-02` | [`submissions/submission_exp54_grand_ens_b.csv`](../submissions/submission_exp54_grand_ens_b.csv) | `EXP-54`: `Grand Ens-B (Full 6-Model Diverse)` | `HOG+LRF+Sobel` | `0.9212` *(10% val)* | `0.9210` | `0.3091` | **`0.91333`** | `961–1,027` | Paduan 6 model; generalisasi LB lebih baik dari `EXP-52` karena memuat `Shift-TTA` |
| `SUB-03` | [`submissions/submission_exp52_lrf_resmlp.csv`](../submissions/submission_exp52_lrf_resmlp.csv) | `EXP-52`: `LRF-ResMLP 512-Res (Mixup+EMA)` | `LRF+HOG (5216)` | `0.9218` *(10% val)* | `0.9218` | `0.2899` | `0.91166` | `982–1,024` | Turun `-1.01%` di LB: tanpa *shift aug*, tanpa *TTA*, dan *selection bias* 1 split 6k |
| **`SUB-04`** | **[`submissions/submission_exp55_5fold_grandmaster.csv`](../submissions/submission_exp55_5fold_grandmaster.csv)** | **`EXP-55`: `5-Fold Blend-A (15-Model Backprop + 5-ShiftTTA)`** | **`4-Paper Unified (12244)`** | **`0.92248`** *(60k OOF)* | **`0.92240`** | **`0.27212`** | *Pending* | **`968–1,022`** | **Zero early-stopping bias, 5-Fold CV penuh (100% data latih), 5-Shift training + 5-Shift TTA (dijalankan di `node580`)** |

> **Audit Val-to-LB Gap (6 Des 2026):** *Adversarial validation* antara `train.csv` dan `test.csv` menghasilkan akurasi `0.5052` (distribusi identik, estimasi derau $\sigma_{\text{train}} = 12.213$ vs $\sigma_{\text{test}} = 12.244$). Penurunan `EXP-52` di Public LB (`0.9218 → 0.91166`) dipicu oleh *single-split best-epoch selection bias*, ketiadaan augmentasi geser & TTA, serta pemakaian hanya 90% data latih. Seluruh eksperimen mulai `EXP-55` menggunakan **5-Fold Stratified OOF (60.000 sampel)** dan **bobot akhir EMA** tanpa *cherry-picking* epoch.

---

## 2. Tonggak Progresi Arsitektur & Fitur

| Tonggak | Experiment ID | Terobosan Utama | Val Acc | $\Delta$ vs Baseline (`EXP-01`) |
| :--- | :---: | :--- | :---: | :---: |
| Baseline Linear Mentah | `EXP-01` | `Perceptron` pada piksel mentah `/255` | `0.6537` | `+0.0000` |
| Pemulihan Geometri Spasial | `EXP-03` | `3×3 Gaussian Blur + Bilinear CoM Alignment` | `0.6953` | `+0.0416` |
| Subruang & Standarisasi Linear | `EXP-08` | `Adaline LMS` + `StandardScaler(Aligned+Sobel)` | `0.8053` | `+0.1516` |
| Kompetisi Prototipe Non-Linear | `EXP-13` | `LVQ1 (25 protos/cls)` di ruang `PCA-80` | `0.8002` | `+0.1465` |
| Proyeksi Acak Analitis (Sobel) | `EXP-32` | `ELM 3-Seed Multi-Act` pada `Aligned+Sobel (1568)` | `0.8790` | `+0.2253` |
| Deep MLP + BatchNorm + Shift-TTA | `EXP-42` | `MLP-Sobel 512-256-128 (AdamW + Shift-TTA)` | `0.8995` | `+0.2458` |
| Deskriptor Gradien Lokal HOG | `EXP-47` | `ELM 5-Seed Bagged (H=6000)` pada `Blur+HOG (2080)` | `0.8980` | `+0.2443` |
| Residual MLP + Mixup + EMA | `EXP-49` | `ResMLP-A 512-Res (LeakyReLU, Mixup+EMA, TTA)` | `0.9165` | `+0.2628` |
| Kalibrasi Ensemble Terbaik (`NLL`) | `EXP-53` | `Grand Ens-A (ResMLP-A+B + LRF-MLP)` | `0.9198` | `+0.2661` (`NLL 0.2702`) |
| **Puncak Akurasi Validasi (#1)** | **`EXP-52`** | **`LRF-ResMLP 512-Res (LRF Conv 3×3+5×5 + HOG + Mixup + EMA)`** | **`0.9218`** | **`+0.2681`** |

---

## 3. Log Lengkap 54 Kombinasi Ablasi (`EXP-01` s.d. `EXP-54`)

### Blok A — Multiclass Perceptron (`EXP-01` s.d. `EXP-04`)

| ID | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Waktu (s) | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `EXP-01` | `Perceptron (lr=0.01)` | `Raw / 255` | `0.6537` | `0.6211` | `18.6` | Baseline tanpa alignment |
| `EXP-02` | `Perceptron (lr=0.01)` | `StandardScaler(Raw)` | `0.6218` | `0.6252` | `7.4` | Z-score memperkuat derau tepi mentah |
| `EXP-03` | `Perceptron (lr=0.01)` | `Aligned+Blur (784)` | `0.6953` | `0.6607` | `5.3` | Dampak langsung CoM alignment (`+4.16%`) |
| `EXP-04` | `Perceptron (lr=0.01)` | `PCA-80 (Aligned)` | `0.7255` | `0.7301` | `1.6` | Kompresi PCA mengurangi dimensi derau |

### Blok B — Adaline / Widrow-Hoff LMS (`EXP-05` s.d. `EXP-08`)

| ID | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Waktu (s) | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `EXP-05` | `Adaline LMS (reg=1e-4)` | `Raw / 255` | `0.6332` | `0.6097` | `3.3` | LMS linear mentah |
| `EXP-06` | `Adaline LMS (reg=1e-4, unscaled)` | `Aligned+Blur (784)` | `0.1130` | `0.0374` | `3.0` | Divergensi LMS saat fitur non-zero-mean (`η > 2/λ_max`) |
| `EXP-07` | `Adaline LMS (reg=1e-3)` | `StandardScaler(Aln)` | `0.7787` | `0.7703` | `4.3` | Stabil setelah zero-mean scaling |
| `EXP-08` | `Adaline LMS (reg=1e-3)` | `StandardScaler(Sobel)` | `0.8053` | `0.8017` | `7.6` | Terbaik di keluarga linear (`+15.16%` vs `EXP-01`) |

### Blok C — Learning Vector Quantization (`EXP-09` s.d. `EXP-14`)

| ID | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Waktu (s) | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `EXP-09` | `LVQ1 (10 protos/cls)` | `Aligned+Blur (784)` | `0.7807` | `0.7767` | `18.2` | Dimensi penuh 784 |
| `EXP-10` | `LVQ1 (5 protos/cls)` | `PCA-80 (Aligned)` | `0.7493` | `0.7420` | `7.1` | Kapasitas prototipe minimal |
| `EXP-11` | `LVQ1 (10 protos/cls)` | `PCA-80 (Aligned)` | `0.7778` | `0.7729` | `8.9` | 2× lebih cepat di PCA-80 |
| `EXP-12` | `LVQ1 (15 protos/cls)` | `PCA-80 (Aligned)` | `0.7840` | `0.7788` | `11.3` | Dipakai untuk rekaman GIF 2 |
| `EXP-13` | `LVQ1 (25 protos/cls)` | `PCA-80 (Aligned)` | `0.8002` | `0.7954` | `14.5` | Terbaik di keluarga LVQ |
| `EXP-14` | `LVQ2.1 (15 protos/cls)` | `PCA-80 (Aligned)` | `0.7995` | `0.7938` | `15.6` | Dual-prototype margin update mengungguli LVQ1 (`15p`) |

### Blok D — Extreme Learning Machine Klasik (`EXP-15` s.d. `EXP-32`)

| ID | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Val NLL | Waktu (s) | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `EXP-15` | `ELM (H=2500, reg=5)` | `Raw / 255` | `0.7973` | `0.7927` | — | `5.5` | Mentah tanpa alignment |
| `EXP-16` | `ELM (H=2500, reg=50)` | `StandardScaler(Raw)` | `0.7925` | `0.7874` | — | `4.1` | Z-score citra mentah |
| `EXP-17` | `ELM (H=2500, reg=5)` | `Int-Aligned+Blur` | `0.8558` | `0.8539` | — | `6.1` | Alignment piksel bulat |
| `EXP-18` | `ELM (H=2500, reg=5)` | `Aligned+Blur (784)` | `0.8598` | `0.8579` | — | `3.7` | Sub-piksel bilinear unggul atas integer |
| `EXP-19` | `ELM (H=2500, reg=5)` | `Aligned+Sobel (1568)` | `0.8625` | `0.8608` | — | `4.1` | Fusi intensitas + magnitudo Sobel |
| `EXP-20` | `ELM (H=2500, reg=5)` | `Aligned+SobelXY (3136)` | `0.8683` | `0.8668` | — | `5.4` | Sobel lengkap (`Mag + Gx + Gy`) |
| `EXP-21` | `ELM (H=2500, act=relu)` | `Aligned+Sobel (1568)` | `0.8625` | `0.8608` | — | `3.6` | Uji aktivasi ReLU |
| `EXP-22` | `ELM (H=2500, act=lrelu)` | `Aligned+Sobel (1568)` | `0.8630` | `0.8612` | — | `6.2` | LeakyReLU sedikit unggul |
| `EXP-23` | `ELM (H=2500, act=tanh)` | `Aligned+Sobel (1568)` | `0.8502` | `0.8474` | — | `4.4` | Saturasi simetris lebih lemah |
| `EXP-24` | `ELM (H=2500, act=sigmoid)` | `Aligned+Sobel (1568)` | `0.8253` | `0.8216` | — | `5.5` | Sigmoid melemahkan proyeksi acak |
| `EXP-25` | `ELM (H=500, reg=3)` | `Aligned+Sobel (1568)` | `0.8315` | `0.8285` | — | `0.6` | Underfitting ($H$ kecil) |
| `EXP-26` | `ELM (H=1500, reg=3)` | `Aligned+Sobel (1568)` | `0.8532` | `0.8509` | — | `1.6` | Kapasitas menengah |
| `EXP-27` | `ELM (H=5000, reg=1)` | `Aligned+Sobel (1568)` | `0.8765` | `0.8755` | — | `11.3` | Regularisasi ringan |
| `EXP-28` | `ELM (H=5000, reg=3)` | `Aligned+Sobel (1568)` | `0.8765` | `0.8754` | — | `9.8` | Titik optimal pada Sobel |
| `EXP-29` | `ELM (H=5000, reg=50)` | `Aligned+Sobel (1568)` | `0.8707` | `0.8693` | — | `9.8` | Over-regularized |
| `EXP-30` | `ELM (H=5000) + Flip-TTA` | `Aligned+Sobel (1568)` | `0.8500` | `0.8500` | `0.9536` | `10.7` | **Bukti negatif:** Flip merusak kanonik sepatu (`-2.65%`) |
| `EXP-31` | `ELM 3-Seed Ens (Sobel)` | `Aligned+Sobel (1568)` | `0.8788` | `0.8777` | `0.7930` | `27.8` | Bagging 3 proyeksi acak |
| `EXP-32` | `ELM 3-Seed Multi-Act (Sobel)` | `Aligned+Sobel (1568)` | `0.8790` | `0.8778` | `0.8108` | `31.7` | Paduan `ReLU + LeakyReLU + Tanh` |

### Blok E — MLP-Backpropagation: Screening & Baseline Sobel (`EXP-33` s.d. `EXP-42`)

| ID | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Val NLL | Waktu (s) | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `EXP-33` | `MLP-10ep (SGD, Raw)` | `Raw / 255` | `0.7635` | `0.7593` | `0.6600` | `10.4` | Baseline MLP tanpa alignment & BN |
| `EXP-34` | `MLP-10ep (SGD+Mom, Aln)` | `Aligned+Blur (784)` | `0.8568` | `0.8570` | `0.4002` | `13.0` | Alignment + momentum (`+9.33%`) |
| `EXP-35` | `MLP-10ep (Sigmoid, Adam)` | `Aligned+Blur (784)` | `0.8493` | `0.8485` | `0.4197` | `17.7` | Efek saturasi / vanishing gradient |
| `EXP-36` | `MLP-10ep (Tanh, Adam)` | `Aligned+Blur (784)` | `0.8652` | `0.8651` | `0.3647` | `23.3` | Aktivasi simetris nol-tengah |
| `EXP-37` | `MLP-10ep (ReLU+BN, Adam)` | `Aligned+Blur (784)` | `0.8832` | `0.8828` | `0.3191` | `22.6` | BatchNorm menstabilkan konvergensi |
| `EXP-38` | `MLP-10ep (AdamW+Sobel)` | `Aligned+Sobel (1568)` | `0.8845` | `0.8834` | `0.3496` | `43.5` | Regularisasi + fitur Sobel |
| `EXP-39` | `MLP-10ep (+Flip&Shift Aug)` | `Aligned+Sobel (1568)` | `0.8717` | `0.8705` | `0.3839` | `51.4` | Flip menurunkan akurasi sepatu |
| `EXP-40` | `MLP-10ep (+Shift±1 Aug)` | `Aligned+Sobel (1568)` | `0.8738` | `0.8743` | `0.3732` | `52.1` | Shift ±1 px menjaga orientasi |
| `EXP-41` | `MLP-Sobel 512-256-128 (Single)` | `Aligned+Sobel (1568)` | `0.8992` | `0.8988` | `0.3101` | `247.7` | Training penuh 40 epoch |
| `EXP-42` | `MLP-Sobel 512-256-128 (Shift-TTA)` | `Aligned+Sobel (1568)` | `0.8995` | `0.8991` | `0.3095` | `247.7` | Shift-TTA ±1 px pada Sobel |

### Blok F — High-Ceiling & Generalization Upgrade: HOG, ELM-LRF, ResMLP-EMA & Ensemble (`EXP-43` s.d. `EXP-54`)

| ID | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Val NLL | Waktu (s) | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `EXP-43` | `ELM (H=5000, reg=5)` | `Blur+HOG (2080)` | `0.8908` | `0.8900` | `0.7614` | `16.0` | Lonjakan `+1.43%` ELM dari fitur HOG |
| `EXP-44` | `ELM (H=7000, reg=5)` | `Blur+HOG+Sobel (2864)` | `0.8973` | `0.8967` | `0.7458` | `24.4` | Kapasitas tinggi pada HOG+Sobel |
| `EXP-45` | `ELM-LRF Direct Ridge (3920)` | `LRF Conv 3×3+5×5` | `0.8758` | `0.8741` | `0.8768` | `2.6` | Ridge langsung di ruang konvolusi ortogonal |
| `EXP-46` | `2-Stage ELM-LRF (H=6000)` | `LRF Conv 3×3+5×5` | `0.8910` | `0.8900` | `0.7619` | `15.1` | Implementasi Huang et al. (2015) |
| `EXP-47` | `ELM 5-Seed Bagged Ens (H=6000)` | `Blur+HOG (2080)` | `0.8980` | `0.8971` | `0.7480` | `67.9` | ELM terbaik keseluruhan |
| `EXP-48` | `ResMLP-A 512-Res (LeakyReLU, Mixup) (Single)` | `Blur+HOG (2080)` | `0.9153` | `0.9152` | `0.2897` | `597.1` | Best ep 36 |
| `EXP-49` | `ResMLP-A 512-Res (LeakyReLU, Mixup) (Shift-TTA)` | `Blur+HOG (2080)` | `0.9165` | `0.9165` | `0.2845` | `597.1` | Shift-TTA + Weight EMA |
| `EXP-50` | `ResMLP-B 640-Res (SiLU, Cutout) (Single)` | `Blur+HOG (2080)` | `0.9125` | `0.9124` | `0.2802` | `610.7` | Best ep 39 |
| `EXP-51` | `ResMLP-B 640-Res (SiLU, Cutout) (Shift-TTA)` | `Blur+HOG (2080)` | `0.9137` | `0.9136` | `0.2747` | `610.7` | Cutout + SiLU + EMA |
| **`EXP-52`** | **`LRF-ResMLP 512-Res (Mixup+EMA)`** | **`LRF+HOG (5216)`** | **`0.9218`** | **`0.9218`** | `0.2899` | `381.3` | **Peringkat #1 Leaderboard (Best ep 33)** |
| `EXP-53` | `Grand Ens-A (ResMLP-A+B + LRF-MLP)` | `Multi-View HOG+LRF` | `0.9198` | `0.9198` | **`0.2702`** | `1589.1` | Kalibrasi probabilitas (NLL) terbaik |
| `EXP-54` | `Grand Ens-B (Full 6-Model Diverse)` | `HOG+LRF+Sobel` | `0.9212` | `0.9210` | `0.3091` | `1589.1` | Paduan 6 model heterogen |

---

## 4. Eksperimen Lanjutan Berbasis Literatur (`scripts/` — 5-Fold Stratified CV di `node580`)

### 4.1 Screening Representasi Fitur Berbasis Paper (`scripts/exp_track1_features.py`, Fold-0: `48k/12k`)

| Referensi Paper | Fitur (Pure-NumPy) | Dimensi | Linear Ridge (12k Val) | `ELM(6000)` (12k Val) |
| :--- | :--- | :---: | :---: | :---: |
| Coates, Ng & Lee (AISTATS 2011) | `Coates-Ng ZCA Patch K-Means (K=96, 4×4 pool)` | `3,072` | `0.8805` | `0.8908` |
| Bruna & Mallat (IEEE TPAMI 2013) | `Multi-Scale 2D Gabor 7×7 Modulus` | `3,136` | `0.8781` | `0.8952` |
| Coates-Ng + Dalal & Triggs (2005) | `Coates-Ng ZCA + HOG 4×4` | `4,368` | `0.8890` | `0.8951` |
| Gabungan 3 Paper | `Coates-Ng ZCA + Gabor 7×7 + HOG 4×4` | `7,504` | `0.8925` | `0.8957` |

### 4.2 `EXP-55`: 5-Fold Parallel Multi-Shift Grandmaster Pipeline (`scripts/exp_5fold_grandmaster.py`)

Dijalankan penuh pada **AMD EPYC 7742 (256 threads)** di `node580-ai-hub.ub.ac.id` (`53m 43s` total *wall-clock* untuk 5 *shift views* + 20 model *pure-NumPy*):
- **Fitur 4-Paper Terpadu (`12,244` dimensi × 5 *exact image-level shifts*: pusat + `±1 px`)**: *Soft-Denoised Sharp Bilinear Alignment* (`784`) + *1st/2nd-Order Complex Gabor Scattering* (`1,824`) + *Multi-Scale Signed-Phase PCANet `3×3` & `5×5`* (`3,920`) + *Coates-Ng ZCA `K=128`* (`4,096`) + *Multi-Scale HOG `4×4` & `7×7`* (`1,620`).
- **Protokol Anti-Overfitting**: *StandardScaler* di-*fit* ketat per fold; tiap epoch melatih model pada *shift view* acak + *Mixup* ($\alpha=0.3$) + *Gaussian feature noise* + *AdamW* + *Weight EMA*; evaluasi memakai **bobot akhir EMA (nol *early-stopping bias*)** + **5-View Image-Level Shift-TTA**.

| Model / Blend (`EXP-55`, 60.000-Sample OOF) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | **60k OOF Acc** | **Macro-F1** | **OOF NLL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `5-Fold ResMLP-LReLU (w=768, 5-ShiftTTA)` | `0.9177` | `0.9208` | `0.9221` | `0.9236` | `0.9193` | `0.92068` | `0.92053` | `0.28399` |
| `5-Fold ResMLP-SiLU (w=768, 5-ShiftTTA)` | `0.9178` | `0.9223` | `0.9233` | `0.9255` | `0.9225` | `0.92230` | `0.92219` | `0.27691` |
| `5-Fold WideMLP-SiLU (1024-512-256, 5-TTA)` | `0.9177` | `0.9228` | `0.9207` | `0.9257` | `0.9222` | `0.92183` | `0.92178` | **`0.26415`** |
| `5-Fold MultiShift-ELM (H=8000, T=8.0, 240k/fold)` | `0.8988` | `0.9035` | `0.9055` | `0.9081` | `0.9025` | `0.90367` | `0.90291` | `0.30648` |
| **`Blend-A (15-Model Backprop Equal: 1/3 each)`** *(SUB-04)* | — | — | — | — | — | **`0.92248`** | **`0.92240`** | `0.27212` |
| `Blend-B (0.35 M1 + 0.35 M2 + 0.25 M3 + 0.05 ELM)` | — | — | — | — | — | `0.92232` | `0.92221` | `0.27131` |
| `Blend-C (0.33 M1 + 0.33 M2 + 0.24 M3 + 0.10 ELM)` | — | — | — | — | — | `0.92238` | `0.92225` | `0.26968` |
| `Blend-D (0.30 M1 + 0.30 M2 + 0.25 M3 + 0.15 ELM)` | — | — | — | — | — | `0.92230` | `0.92212` | `0.26805` |

- **Artefak Tersimpan di `node580`:** `data/processed/grandmaster_5fold/fold_{0..4}_preds.npz` (siap langsung di-*blend* dengan cabang Pure-NumPy 2D CNN `EXP-56` tanpa melatih ulang `EXP-55`).
