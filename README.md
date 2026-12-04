# Machine Learning Final Project — Multimodal Wearable BFRB Detection
- **Authors**: Tian Qiu (`60145980`), Shicheng Zhang (`60145630`)
- **Course**: Machine Learning for Signal Processing
- **Note**: 本仓库为最终代码与实验复现仓库，不包含论文 LaTeX 源码。

---

<p align="center">
  <img src="assets/fig_arch.png" alt="StageAttn-CNN Architecture Overview" width="95%"/>
</p>

## 1. Dataset & Preprocessing

- **Competition / Benchmark**: [CMI - Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/overview)
- **Data Setup**: Download and extract `train.csv`, `train_demographics.csv`, `test.csv`, and `test_demographics.csv` locally (`.gitignore` excludes raw `.csv` files and large caches).
- **Preprocessing Notebook**: [`data_preprocessing.ipynb`](data_preprocessing.ipynb)
- **Key Pathologies Addressed**:
  1. **Hardware & Handedness Alignment**: $180^\circ$ $z$-axis rotation for inverted recordings (`204` sequences) with symmetric ToF/THM channel reordering, plus left-handed mirroring (`1,020` sequences) into a unified right-handed frame.
  2. **Quaternion Continuity & Pre-Scaler Kinematics**: Consecutive sign alignment ($q_t \cdot q_{t-1} < 0$) and physical feature derivation **before** `StandardScaler` (`39` IMU channels + `5` THM = `44` channels, fit strictly on valid frames `M=1`).
  3. **Tail-Aligned Buffer & ToF Sentinel**: `140`-frame right-aligned sequences with left zero-padding; `-1` out-of-range ToF sentinels are masked rather than treated as `0 mm` contact.

---

## 2. Model: `StageAttn-CNN`

Our framework combines physics-first calibration with mask-consistent multimodal fusion:

1. **Dual Masking & Synchronous Augmentation**:
   - **Valid-Frame Masking**: Propagates valid-frame mask $M_t = \mathbb{I}[t \ge T - L]$ through residual convolutions, `MaskedSE` channel squeezing, and attention logits (`-1e4` masking) so short gestures are never diluted by left-padding.
   - **Modality Dropout ($p = 0.30$)**: Randomly zeroes THM channels and sets ToF pixels to `-1.0` during training to prevent collapse under IMU-only evaluation.
   - **Synchronous Augmentation**: Applies matched temporal stretching $\mathcal{U}(0.85, 1.15)$, temporal shifting ($\pm 15\%$), IMU jitter/noise, and 1-pixel ToF spatial shifts prior to masking.
2. **Modality-Specific Encoders & 2D Spatial ToF**:
   - Dual masked 1D SE-ResNet branches with learnable $k=15$ LPF/HPF decomposition for acceleration and quaternion-vector/angular-velocity streams (`128 x T/2` each).
   - Padding-free $2 \times 2$ `Conv2d` + `AdaptiveAvgPool2d((2, 2))` ToF encoder (`8x8 -> 6x6 -> 2x2`, `160` quadrant-preserving channels + `5` THM) modulated by a scalar `GateMLP` quality gate (`g in (0, 1)`).
3. **Intermediate Fusion & Gradient-Stopped Stage Pooling**:
   - Concatenates `[h_a, h_r, g * h_s]` (`384 ch`) and projects via `Conv1d(k=5)` to `H_seq (256 x T/2)`.
   - A lightweight local-IMU `Stage Segmenter` predicts 4-stage frame probabilities; **`stop_grad`** prevents sequence-level classification gradients from corrupting stage boundaries while guiding 4-stage prototype cross-attention (`1024 -> 256 -> 128`) with 18-class + binary heads.

---

## 3. Experimental Results

All evaluations use a strict subject-disjoint 5-fold `StratifiedGroupKFold` split (Fold 0: 16 subjects / 1,528 sequences held-out test; Fold 1: 16 subjects validation; Folds 2–4: 49 subjects training).

### Main Benchmark (Fold 0, 140-frame, Modality Dropout $p=0.30$)

| Method | Full H-F1 | Macro F1 | IMU-Only H-F1 | Mean H-F1 |
| :--- | :---: | :---: | :---: | :---: |
| MLP | 0.7531 | 0.5307 | 0.6677 | 0.7104 |
| CNN-BiLSTM-Transformer | 0.7765 | 0.5702 | 0.7011 | 0.7388 |
| CNN-BiGRU | 0.7863 | 0.5857 | 0.7205 | 0.7534 |
| 1D SE-CNN | 0.8042 | 0.6224 | 0.7166 | 0.7604 |
| Dilated-ASPP CNN | 0.8058 | 0.6236 | 0.7306 | 0.7682 |
| **StageAttn-CNN (Ours)** | **0.8882** | **0.7784** | **0.8264** | **0.8573** |

### Key Single-Factor Ablations (Fold 0)
- **w/o Modality Dropout ($p=0$)**: `0.7184` Mean H-F1 (`-0.1389`; IMU-Only drops to `0.5549`)
- **w/o Data Calibration**: `0.8212` Mean H-F1 (`-0.0361`)
- **w/o First-Order Differentials**: `0.8289` Mean H-F1 (`-0.0284`)
- **w/o Synchronous Augmentation**: `0.8336` Mean H-F1 (`-0.0237`)
- **w/o 2D ToF Spatial CNN (Global Pool)**: `0.8383` Mean H-F1 (`-0.0190`)
- **w/o Stop-Gradient**: `0.8426` Mean H-F1 (`-0.0147`)
- **w/o Valid-Frame Masking in SE**: `0.8455` Mean H-F1 (`-0.0118`)

### Stability & Official Kaggle Blind-Test Evaluation
- **3-Run Stability (`StageAttn-CNN`)**: `0.8879 ± 0.0011` Full H-F1, `0.7792 ± 0.0036` Macro F1, `0.8156 ± 0.0097` IMU-Only H-F1, `0.8518 ± 0.0052` Mean H-F1 (`4x` lower Full H-F1 variance than adding RoPE self-attention).
- **Official Kaggle Blind Server (Standalone Single Model, no ensembling/distillation/TTA)**: **`0.8282` Public H-F1** / **`0.8233` Private H-F1**.

---

## 4. Repository Structure & Usage

```text
.
├── assets/
│   └── fig_arch.png                 # 3-stage architecture overview
├── cache/
│   └── train_meta_v1.csv            # Sequence metadata index
├── kaggle_evaluation/               # Official Kaggle inference gateway
├── results/
│   └── raw_baselines_summary.json   # Standard baseline Fold 0 metrics
├── data_preprocessing.ipynb         # Exploratory & preprocessing notebook
├── cmi_data.py, cmi_metric.py       # Subject-disjoint split & Hierarchical F1
├── cmi_fix_logic.py, cmi_clean_140.py  # Physics-first calibration & 140-frame cache
├── cmi_our_attn_140.py              # StageAttn-CNN architecture & stage attention
├── cmi_ablate_attn.py               # Controlled Fold 0 training & ablations
├── cmi_raw_baselines.py             # Standard multimodal baselines (Table 1)
├── kaggle_notebook.py               # Self-contained Kaggle submission script
└── requirements.txt
```

### Quick Start
```bash
pip install -r requirements.txt

# 1. Run standard baselines (Fold 0)
python cmi_raw_baselines.py

# 2. Run StageAttn-CNN & ablations
python cmi_ablate_attn.py

# 3. Kaggle official inference entrypoint (requires trained checkpoint bundle)
python kaggle_notebook.py
```
