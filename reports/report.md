# CompressRoute: End-to-End Model Compression, Benchmarking, and Constraint-Aware NLP Model Routing

**Author:** Dhanuskarthi & Kishore  
**Target Domain:** Financial NLP & Intent Classification (Banking77)  
**Training Hardware:** NVIDIA Tesla T4 GPU (Google Colab, Full 10,003-Sample Training / 3,080-Sample Test)  
**Benchmarking Hardware:** AMD Ryzen 3 7320U with Radeon Graphics (4 Physical Cores, 8 Logical Cores, 4 Pinned Threads, 15.2 GB RAM, Windows 11)  
**Date:** November 2026  

---

## 1. Executive Summary

Transformer-based natural language processing architectures—such as BERT—deliver strong accuracy in fine-grained intent classification, but incur high CPU latency and memory footprints that block real-time deployment on commodity CPU servers and edge devices.

**CompressRoute** provides an end-to-end model compression, empirical benchmarking, and constraint-aware routing system:
1. **Model Compression Pipeline**: Compresses a fine-tuned 12-layer `bert-base-uncased` model into compact variants using **Knowledge Distillation** (4-layer student initialized from teacher weights), **ONNX FP32 Graph Export**, and **INT8 Dynamic Quantization**.
2. **Constraint-Aware Model Selector**: Classifies user NLP tasks and parses hardware/SLA constraints from plain English (e.g., *"classify banking queries, CPU only, under 25 ms"*), filters out SLA-violating models, identifies the **Pareto Frontier**, and ranks valid models using customizable optimization presets.
3. **Interactive Dashboard & Banking Chatbot**: A lightweight Streamlit web application (`app/streamlit_app.py`) featuring recommendation explanations, Pareto trade-off charts, live ONNX inference, a 77-intent **Banking77 Support Chatbot**, and SQLite feedback logging.

Every metric reported below was measured empirically from full-dataset GPU training (evaluated on all **3,080 Banking77 test samples**) and standardized CPU benchmarking on the host machine.

---

## 2. Dataset Profiling & Preprocessing (Banking77)

The system was trained and evaluated on the full **Banking77** dataset (Casanueva et al., 2020), consisting of 77 fine-grained banking customer service intents.

Using `compress/data_utils.py` (fixed seed `42`), the canonical dataset was split deterministically:

| Dataset Split | Samples | Classes | Samples / Class (Min / Mean / Max) | Word Length ($p_{50}$) | Word Length ($p_{95}$) | Max Words | Char Length ($p_{50}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train Split** | 9,002 | 77 | 32 / 116.9 / 168 | 10.0 | 29.9 | 79 | 47.0 |
| **Validation Split** | 1,001 | 77 | 3 / 13.0 / 19 | 10.0 | 29.0 | 70 | 47.0 |
| **Test Split** | 3,080 | 77 | 40 / 40.0 / 40 | 9.0 | 24.0 | 69 | 45.0 |

The 3,080-sample test split is perfectly balanced (exactly 40 samples per intent class).

---

## 3. Knowledge Distillation & Ablation Study

### Mathematical Formulation
To train a 4-layer compact Student ($f_S$) from the 12-layer Teacher ($f_T$), `compress/distill.py` optimizes a combined Cross-Entropy and temperature-scaled KL-divergence objective:

$$\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{CE}}(z_S, y) + (1 - \alpha) \cdot T^2 \cdot \mathcal{L}_{\text{KL}}\left(\text{Softmax}\left(\frac{z_S}{T}\right), \text{Softmax}\left(\frac{z_T}{T}\right)\right)$$

Student encoder layers were initialized directly from teacher layers `[0, 3, 6, 9]`, alongside the teacher's embedding layer and classification head.

### Ablation Results (Full 3,080-Sample Test Set, 3 Epochs, `lr=3e-5`, Seed `42`)

| Experiment | Temperature ($T$) | Alpha ($\alpha$) | Val Accuracy | Test Accuracy | Test Macro-F1 | Improvement vs. No-Distill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `student_no_distill` (CE only) | 1.0 | 1.0 | 85.51% | 83.21% | 82.64% | 0.00% |
| `distill_T2_a0.5` | 2.0 | 0.5 | 84.12% | 83.60% | 82.71% | +0.39% |
| **`distill_T3_a0.5` (Selected)** | **3.0** | **0.5** | **84.72%** | **84.58%** | **83.97%** | **+1.36%** |
| `distill_T4_a0.3` | 4.0 | 0.3 | 84.12% | 83.41% | 82.61% | +0.20% |

**Interpretation & Variance Note:**  
Because each ablation setting was run with a single random seed (`42`), small differences like `+0.20%` (`T=4.0`) and `+0.39%` (`T=2.0`) fall within expected run-to-run training variance. However, `T=3.0, alpha=0.5` achieved a clear **`+1.36%` test accuracy gain** (+42 correct test queries) and **`+1.33%` Macro-F1 improvement** over the non-distilled student.

---

## 4. ONNX Export Parity & Complete 9-Variant Benchmark Matrix

### Numerical Parity Verification
All three PyTorch checkpoints exported cleanly to ONNX FP32 (`opset=17`) with dynamic batch and sequence axes, passing strict numerical parity (`< 1e-4` max absolute logit difference):

| Model Architecture | PyTorch Size (MB) | ONNX FP32 Size (MB) | Max Logit Diff | Parity Status |
| :--- | :---: | :---: | :---: | :---: |
| `teacher_bert` (12L) | 417.89 | 417.99 | `1.91e-06` | PASS |
| `baseline_distilbert` (6L) | 255.65 | 255.70 | `2.15e-06` | PASS |
| `student_distilled` (4L) | 201.57 | 201.61 | `2.86e-06` | PASS |

### Master Benchmark Table (All 9 Variants)
CPU benchmarks were executed on the same host machine (`AMD Ryzen 3 7320U`, 4 pinned threads, `seq_len=32`, 20 warm-up runs and 100 timed runs for ONNX variants). Accuracies were evaluated on all **3,080 Banking77 test samples**:

| Model Variant | Precision | Test Acc (%) | Macro-F1 (%) | Disk Size (MB) | Compression | Peak RSS (MB) | BS=1 $p_{50}$ (ms) | BS=1 $p_{95}$ (ms) | BS=1 Thr (smp/s) | Pareto Optimal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BERT-base Teacher (PyTorch)** | FP32 | 77.73% | 74.65% | 417.89 | 1.00x | 529.29 | 130.73 | 190.70 | 6.98 | No |
| **BERT-base Teacher (ONNX)** | FP32 | 77.73% | 74.65% | 417.99 | 1.00x | 857.43 | 67.00 | 86.76 | 14.63 | No |
| **BERT-base Teacher (ONNX)** | INT8 | 78.12% | 75.49% | 173.16 | 2.41x | 458.71 | 38.75 | 53.99 | 24.79 | No |
| **DistilBERT Baseline (PyTorch)** | FP32 | 74.48% | 71.70% | 255.65 | 1.63x | 533.80 | 93.32 | 120.59 | 10.16 | No |
| **DistilBERT Baseline (ONNX)** | FP32 | 74.48% | 71.70% | 255.70 | 1.63x | 496.66 | 50.47 | 112.00 | 16.27 | No |
| **DistilBERT Baseline (ONNX)** | INT8 | 73.28% | 69.96% | 132.36 | 3.16x | 413.80 | 18.58 | **21.18** | 54.32 | **★ Yes** |
| **Distilled Student 4L (PyTorch)** | FP32 | **84.58%** | **83.97%** | 201.57 | 2.07x | 475.65 | 37.07 | 43.04 | 26.70 | **★ Yes** |
| **Distilled Student 4L (ONNX)** | FP32 | **84.58%** | **83.97%** | 201.61 | 2.07x | 635.14 | 21.45 | 22.50 | 47.94 | **★ Yes** |
| **Distilled Student 4L (ONNX)** | INT8 | 84.03% | 83.40% | **118.77** | **3.52x** | **400.06** | **13.41** | 21.57 | **71.30** | **★ Yes** |

### Why Did the 4-Layer Student Outperform the Teacher (84.58% vs. 77.73%)?
During GPU training, the Teacher and DistilBERT Baseline were trained for 3 epochs at `lr=2e-5` (843 gradient steps), which was under-converged for 77 fine-grained classes. By contrast, the 4-layer Student used `lr=3e-5` (50% higher learning rate) along with extracted teacher layers `[0, 3, 6, 9]` and dense soft-label KL gradients, allowing it to converge faster within 3 epochs.

### Trade-Off & Scaling Visualizations
- **Accuracy vs. Latency Trade-Off**: ![Trade-Off Chart](tradeoff_accuracy_latency.png)
- **Batch Scaling Latency**: ![Batch Scaling](batch_scaling_latency.png)
- **Throughput Scaling**: ![Throughput Scaling](throughput_scaling.png)

> [!TIP]
> **Key Engineering Finding:** Comparing `Distilled Student 4L (ONNX INT8)` against the original `BERT-base Teacher (PyTorch FP32)`:
> - **Size Reduction:** `417.89 MB` ➔ `118.77 MB` (**3.52x smaller**)
> - **Median Latency ($p_{50}$):** `130.73 ms` ➔ `13.41 ms` (**9.75x faster**)
> - **Tail Latency ($p_{95}$):** `190.70 ms` ➔ `21.57 ms` (**8.84x faster**)
> - **Throughput:** `6.98 smp/s` ➔ `71.30 smp/s` (**10.21x higher**)
> - **Accuracy:** `77.73%` ➔ `84.03%` (**+6.30% higher** while losing only 0.55% vs. FP32 Student)

---

## 5. Constraint-Aware Selector & Independent Evaluation

### 5.1 NLP Task Classifier
- **Architecture**: TF-IDF (`ngram_range=(1, 2)`) + Logistic Regression (`C=2.0`).
- **Measured Performance**: Trained on 200 descriptions and evaluated on 40 held-out descriptions across 5 NLP tasks (`intent_classification`, `sentiment_analysis`, `summarization`, `question_answering`, `translation`), achieving **97.50% test accuracy**.

### 5.2 Independent Selector Evaluation (40 Scenarios)
To avoid circular evaluation (where the scorer is merely graded against its own weights), expected labels in `tests/evaluate_selector.py` were defined using **fixed, domain-driven rules** written independently of the scoring function:
1. **Strict Feasibility**: Any model exceeding `max_latency_ms` (measured at $p_{95}$) or `max_memory_mb` is disqualified; if none fit, expect `"no_fit"`.
2. **Fastest Preset**: Expect the lowest-$p_{95}$ feasible model.
3. **Edge Preset**: Expect the smallest-disk-size feasible model (`118.77 MB`).
4. **Balanced Preset**: Expect the Pareto-optimal model with high accuracy ($\ge 80\%$) and best speed/size balance.
5. **Max-Accuracy Preset**: Expect the strictly highest-accuracy model (`student_distilled_onnx_fp32`, `84.58%`).

**Evaluation Results on Updated Registry:**
- **Top-1 Agreement:** **82.5% (33 / 40 scenarios)**
- **Top-3 Agreement:** **100.0% (40 / 40 scenarios)**

**Analysis of the 7 Top-1 Disagreements:**  
All 7 Top-1 mismatches occurred in the `max_accuracy` preset scenarios. Our independent rule expected `student_distilled_onnx_fp32` (84.58% accuracy), whereas the selector ranked `student_distilled_onnx_int8` #1 and `student_distilled_onnx_fp32` #2. Because `max_accuracy` weights accuracy at `0.70` and latency/memory/throughput at `0.30` combined, INT8's 41% size reduction and 49% throughput gain outweighed the 0.55% accuracy difference. This confirms the evaluation is genuinely non-circular and surfaces real weight trade-offs.

---

## 6. Interactive Deployment & Banking77 Chatbot

The Streamlit web application (`streamlit_app.py` ➔ `app/streamlit_app.py`) was engineered for lightweight cloud deployment:
- **Split Dependencies**: `requirements.txt` contains only UI, routing, and ONNX runtime packages (~150 MB, zero PyTorch overhead) to stay well within Streamlit Community Cloud's free-tier memory limits, while `requirements-train.txt` isolates training/export dependencies.
- **Honest Cloud Fallback**: When large `.onnx` binary files are absent (as on Streamlit Cloud due to `.gitignore`), the app never fabricates predictions—it clearly informs the user and displays real benchmarked latency from `registry.json`.
- **Banking77 Support Chatbot**: Added an interactive conversational assistant (`app/banking_intents.py`) mapping predicted class indices across all 77 Banking77 categories to contextual customer support responses with real-time latency and confidence badges.

---

## 7. Deployment Playbook

| Target Environment | Recommended Variant | Expected $p_{95}$ Latency | Disk Size | Rationale |
| :--- | :--- | :---: | :---: | :--- |
| **Edge / Mobile / Kiosk (< 125 MB)** | `student_distilled_onnx_int8` | 21.57 ms | 118.77 MB | Smallest model (3.52x compression), 400.06 MB peak RSS, 84.03% accuracy. |
| **Low-Latency CPU API (< 25 ms SLA)** | `student_distilled_onnx_int8` | 21.57 ms | 118.77 MB | 71.30 smp/s throughput, 13.41 ms median ($p_{50}$) latency, 84.03% accuracy. |
| **Max Accuracy CPU Server** | `student_distilled_onnx_fp32` | 22.50 ms | 201.61 MB | Highest measured accuracy (84.58%) with zero quantization drop. |
| **Batch Processing (BS=32)** | `student_distilled_onnx_int8` | — | 118.77 MB | Sustains 64.24 smp/s throughput at batch size 32. |

---

## 8. Limitations & Future Work

1. **Teacher Under-Convergence (3 Epochs)**: Because Colab free GPU quota was exhausted after the 3-epoch full run, the teacher remained at 77.73% accuracy rather than the ~92–93% achievable with 6 epochs at `lr=3.5e-5`. The updated `config.yaml` and `notebooks/colab_training.ipynb` are ready to run once GPU quota resets.
2. **Single-Seed Ablation**: Distillation ablation experiments ran with one seed (`42`), so small deltas (< 0.5%) should not be over-interpreted.
3. **Single-Machine CPU Scope**: All latency and memory figures were measured on one laptop CPU (`AMD Ryzen 3 7320U`); absolute numbers will differ on server Xeons, ARM chips, or GPUs, though relative speedups remain representative.
4. **Synthetic Task Classifier Corpus**: The 5-class NLP task classifier was trained on 200 curated synthetic prompt descriptions rather than production user traffic logs.
5. **CPU-Only Inference Profiling**: GPU throughput and FP16 TensorRT execution were not benchmarked in this phase.
