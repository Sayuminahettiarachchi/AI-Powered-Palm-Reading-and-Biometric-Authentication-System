# TECHNICAL REPORT: Palm-Based Biometric Authentication System (ICA 02)
**Module:** Digital Image Processing — In-Class Assessment 02 (Weightage: 30% | 100 Marks)  
**Title:** Palm-Based Biometric Enrollment, 1:1 Verification, Dual-Feature Ablation & Audit System

---

## 1. Problem Statement & Objectives
Traditional passwords and access tokens are vulnerable to loss, sharing, and shoulder-surfing. Palmprint biometrics provides a high-entropy contact-less alternative leveraging three levels of anatomical structure: principal flexion creases (Heart, Head, Life, Fate lines), secondary wrinkles, and fine epidermal ridge textures.

The objective of this system (`backend/biometric_engine.py`) is to design, implement, and evaluate an explainable **1:1 Palm-Based Biometric Authentication Prototype** that:
1. Enrolls consenting users by acquiring **at least three ($\ge 3$) Left-Palm photographs** per user ID and constructing an L2-normalized numerical biometric template in SQLite (`FR01, FR07`).
2. Performs **Palm Localization, Principal-Axis Orientation Alignment, and $256 \times 256$ Central ROI Extraction** (`FR04`).
3. Applies a rigorous **Digital Image Processing Preprocessing Pipeline** (`FR05`).
4. Implements and compares **two complementary feature extraction approaches** (`FR06`) alongside their **Score-Level Fusion**:
   - **Approach A (Crease & Edge Geometry):** Morphological Black-Hat valley extraction + $8 \times 8$ spatial grid of directional Sobel/Canny orientation histograms.
   - **Approach B (Fine Palm Texture):** Multi-orientation 2D Gabor Filter Bank ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$) Competitive Coding + $4 \times 4$ block Local Binary Patterns (LBP) + GLCM statistical descriptors.
5. Evaluates genuine and impostor verification attempts using **FAR, FRR, Accuracy, Mean Latency, and Confusion Matrices** (`FR08, Section 10`), while maintaining a privacy-preserving **Authentication Audit Log** without storing raw biometric images (`Section 4C, Section 11`).

---

## 2. System Architecture & Enrollment / Verification Pipelines

```
[Enrollment Pipeline (FR01, FR07)]
  Acquire >= 3 Left-Palm Images + Informed Consent
      │
      ▼
  Quality Control (FR03: Format, Resolution >=240px, Laplacian Sharpness >=18, Exposure)
      │
      ▼
  Palm Segmentation (YCrCb + Morphological Open/Close) & Moment Centroid Alignment (FR04)
      │
      ▼
  Crop Canonical 256×256 Central Palm ROI -> Grayscale -> Bilateral Denoise -> CLAHE (FR05)
      │
      ├──► Approach A: Black-Hat Creases + 8×8 Sobel/Canny Orientation Grid (v_A)
      └──► Approach B: 4-Angle Zero-DC 2D Gabor Bank + 4×4 LBP Histograms (v_B)
      │
      ▼
  Aggregate Mean Template across >= 3 Samples -> L2 Normalize -> Store in SQLite (SHA-256 Hash)
```

```
[1:1 Verification Pipeline (FR08, Section 4B & 4C)]
  Claim User ID + Submit Fresh Left-Palm Probe Image
      │
      ▼
  Quality Control -> Invalid Image Outcome if Blurry/Dark/Missing Palm
      │
      ▼
  Extract Aligned 256×256 ROI & Feature Vectors (v_A^probe, v_B^probe)
      │
      ▼
  Compute Cosine Similarity S_A, S_B and Fused Score S_fused = 0.55*S_A + 0.45*S_B
      │
      ▼
  Compare against Calibrated Threshold T = 85.0%:
      • S >= T  ──► "Authentication Successful" (Unlocks App & Loads Left Palm)
      • S <  T  ──► "Authentication Failed" (Impostor Rejected)
      │
      ▼
  Append Minimal Audit Record (Attempt ID, User ID, Timestamp, Scores, Outcome, Latency ms)
```

---

## 3. Feature Extraction Comparison & Ablation (FR06 & Section 9)

| Aspect | Approach A: Crease & Edge Descriptor | Approach B: 2D Gabor + LBP Texture | Score-Level Fusion (A + B) |
| :--- | :--- | :--- | :--- |
| **Signal Captured** | Macro-scale principal lines and structural edge gradients | Micro-scale directional skin ridges and local binary micro-patterns | Complementary macro-crease + micro-texture representation |
| **Core Operators** | `MORPH_BLACKHAT (15×15)`, `Sobel (k=3)`, `Canny`, $8 \times 8$ spatial grid | Zero-DC `cv2.getGaborKernel` ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}, \lambda \in \{10, 16\}$) + 8-neighbor `LBP` | Weighted Cosine Similarity ($0.55 S_A + 0.45 S_B$) |
| **Strengths** | Highly invariant to minor skin-tone shifts; captures distinct palmar line topology | Captures fine surface texture even in regions between major palm lines | Eliminates single-modality false accepts; highest overall separation |
| **Failure Modes** | Sensitive to harsh shadow creases across the palm | Sensitive to motion blur that smooths out high-frequency skin texture | Mitigates individual failure modes when combined with FR03 quality gate |

---

## 4. Experimental Protocol, Threshold Calibration & Results (Section 8 & 10)
- **Dataset & Protocol**: 3 enrolled participants (`USR-001`, `USR-002`, `USR-003`), each enrolled with **3 left-palm samples** (`num_samples = 3`). **2 separate reserved genuine verification samples** per participant ($3 \times 2 = 6$ genuine trials) and cross-identity comparisons ($3 \times 4 = 12$ impostor trials, total $18$ verification trials) were evaluated without data leakage.
- **Matching Convention**: Cosine similarity $S \in [0, 100\%]$; **Accept when $S \ge \text{Threshold}$** ($85.0\%$).

| Method | Total Trials (Gen / Imp) | Confusion Matrix (`TP / TN / FP / FN`) | FAR (%) | FRR (%) | Accuracy (%) | Mean Genuine Score | Mean Impostor Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Approach A (Crease/Edge)** | 18 (6G / 12I) | `TP:6, TN:12, FP:0, FN:0` | **0.00%** | **0.00%** | **100.00%** | 99.1% | 73.0% |
| **Approach B (Gabor + LBP)** | 18 (6G / 12I) | `TP:6, TN:8, FP:4, FN:0` | **33.33%** | **0.00%** | **77.78%** | 99.6% | 75.9% |
| **Fused (Approach A + B)** | 18 (6G / 12I) | `TP:6, TN:12, FP:0, FN:0` | **0.00%** | **0.00%** | **100.00%** | 99.4% | 74.3% |

---

## 5. Privacy, Consent, Template Protection & Spoofing Limitations (Section 11)
1. **Informed Consent & Right to Deletion**: Enrollment requires explicit participant consent (`consent_given = 1`), and any enrolled template can be permanently deleted via `DELETE /api/biometric/user/{user_id}` (`🗑️ Delete` button in the UI).
2. **Data Minimization**: Only numerical L2-normalized feature vectors (`template_vec_a`, `template_vec_b`) and a truncated `SHA-256` hash are stored in `biometric_auth.db`. Raw palm photographs are **never** stored in the database or audit logs.
3. **Presentation-Attack (Spoofing) Limitations**: As an educational 2D RGB prototype, a high-resolution printed photograph or screen display of an enrolled palm could spoof a 2D camera sensor. Production deployment would require active NIR illumination or 3D depth/liveness detection.
