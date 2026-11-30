# CompressRoute: End-to-End Model Compression, Benchmarking, and Constraint-Aware NLP Model Routing

**Author:** Dhanuskarthi & Kishore  
**Target Domain:** Financial NLP & Intent Classification (Banking77)  
**Training Hardware:** NVIDIA Tesla T4 GPU (Kaggle, Full 10,003-Sample Training / 3,080-Sample Test)  
**Benchmarking Hardware:** AMD Ryzen 3 7320U with Radeon Graphics (4 Physical Cores, 8 Logical Cores, 4 Pinned Threads, 15.2 GB RAM, Windows 11)  
**Date:** November 2026  

---

## 1. Executive Summary

Transformer-based natural language processing architectures—such as BERT—deliver strong accuracy in fine-grained intent classification, but incur high CPU latency and memory footprints that block real-time deployment on commodity CPU servers and edge devices.

**CompressRoute** provides an end-to-end model compression, empirical benchmarking, and constraint-aware routing system:
1. **Model Compression Pipeline**: Compresses a fine-tuned 12-layer `bert-base-uncased` model (93.15% test accuracy) into compact variants using **Knowledge Distillation** (4-layer student initialized from teacher weights), **ONNX FP32 Graph Export**, and **INT8 Dynamic Quantization**.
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
To train a 4-layer compact Student ($f_S$) from the 12-layer Teacher ($f_T$, **93.15% accuracy**), `compress/distill.py` optimizes a combined Cross-Entropy and temperature-scaled KL-divergence objective:

$$\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{CE}}(z_S, y) + (1 - \alpha) \cdot T^2 \cdot \mathcal{L}_{\text{KL}}\left(\text{Softmax}\left(\frac{z_S}{T}\right), \text{Softmax}\left(\frac{z_T}{T}\right)\right)$$

Student encoder layers were initialized directly from teacher layers `[0, 3, 6, 9]`, alongside the teacher's embedding layer and classification head.

### Ablation Results (Full 3,080-Sample Test Set, 4 Epochs, `lr=3.5e-5`, Seed `42`)

| Experiment | Temperature ($T$) | Alpha ($\alpha$) | Val Accuracy | Test Accuracy | Test Macro-F1 | Delta vs. No-Distill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `student_no_distill` (CE only) | 1.0 | 1.0 | 90.21% | 90.23% | 90.21% | 0.00% |
| **`distill_T2_a0.5` (Selected)** | **2.0** | **0.5** | **89.11%** | **90.10%** | **90.07%** | **-0.13%** |
| `distill_T3_a0.5` | 3.0 | 0.5 | 89.41% | 89.68% | 89.59% | -0.55% |
| `distill_T4_a0.3` | 4.0 | 0.3 | 89.11% | 89.84% | 89.78% | -0.39% |

**Interpretation & Variance Note:**  
Because each ablation setting was run with a single random seed (`42`), small differences between `-0.13%` (`T=2.0`) and `-0.55%` (`T=3.0`) fall within expected run-to-run variance. Notably, initializing the 4-layer student directly from the converged 93.15% teacher's layers `[0, 3, 6, 9]` already transfers strong representations, allowing the 4-layer student to reach **90.10%–90.23%** accuracy in just 4 epochs (retaining **96.7%** of the 12-layer teacher's accuracy with 3x fewer encoder layers).

---

## 4. ONNX Export Parity & Complete 9-Variant Benchmark Matrix

### Numerical Parity Verification
All three PyTorch checkpoints exported cleanly to ONNX FP32 (`opset=17`) passing strict numerical parity (`< 1e-4` max absolute logit difference, e.g., `4.29e-06` for `teacher_bert`).

### Master Benchmark Table (All 9 Variants)
Accuracies were evaluated on all **3,080 Banking77 test samples** (6 epochs at `lr=3.5e-5` for Teacher and Baseline; 4 epochs for Student). Hardware latencies and memory were measured on the host CPU (`AMD Ryzen 3 7320U`, 4 pinned threads, `seq_len=32`):

| Model Variant | Precision | Test Acc (%) | Macro-F1 (%) | Disk Size (MB) | Compression | Peak RSS (MB) | BS=1 $p_{50}$ (ms) | BS=1 $p_{95}$ (ms) | BS=1 Thr (smp/s) | Pareto Optimal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BERT-base Teacher (PyTorch)** | FP32 | **93.15%** | **93.15%** | 417.89 | 1.00x | 529.29 | 130.73 | 190.70 | 6.98 | **★ Yes** |
| **BERT-base Teacher (ONNX)** | FP32 | **93.15%** | **93.15%** | 417.99 | 1.00x | 857.43 | 67.00 | 86.76 | 14.63 | **★ Yes** |
| **BERT-base Teacher (ONNX)** | INT8 | 92.70% | 92.71% | 173.16 | 2.41x | 458.71 | 38.75 | 53.99 | 24.79 | **★ Yes** |
| **DistilBERT Baseline (PyTorch)** | FP32 | 91.95% | 91.95% | 255.65 | 1.63x | 533.80 | 93.32 | 120.59 | 10.16 | No |
| **DistilBERT Baseline (ONNX)** | FP32 | 91.95% | 91.95% | 255.70 | 1.63x | 496.66 | 50.47 | 112.00 | 16.27 | No |
| **DistilBERT Baseline (ONNX)** | INT8 | 91.33% | 91.36% | 132.36 | 3.16x | 413.80 | 18.58 | **21.18** | 54.32 | **★ Yes** |
| **Distilled Student 4L (PyTorch)** | FP32 | 90.10% | 90.07% | 201.57 | 2.07x | 475.65 | 37.07 | 43.04 | 26.70 | No |
| **Distilled Student 4L (ONNX)** | FP32 | 90.10% | 90.07% | 201.61 | 2.07x | 635.14 | 21.45 | 22.50 | 47.94 | No |
| **Distilled Student 4L (ONNX)** | INT8 | 89.90% | 89.88% | **118.77** | **3.52x** | **400.06** | **13.41** | 21.57 | **71.30** | **★ Yes** |

### Trade-Off & Scaling Visualizations
- **Accuracy vs. Latency Trade-Off**: ![Trade-Off Chart](tradeoff_accuracy_latency.png)
- **Batch Scaling Latency**: ![Batch Scaling](batch_scaling_latency.png)
- **Throughput Scaling**: ![Throughput Scaling](throughput_scaling.png)

> [!TIP]
> **Key Engineering Findings:**
> - **Best Speed / Accuracy Sweet Spot (`DistilBERT Baseline ONNX INT8`):** Retains **91.33%** accuracy (within 1.82% of Teacher) while cutting disk size **3.16x** (`132.36 MB`), reducing $p_{95}$ latency **9.00x** (`190.70 ms` ➔ `21.18 ms`), and boosting throughput **7.78x** (`54.32 smp/s`).
> - **Smallest Edge Footprint (`Distilled Student 4L ONNX INT8`):** Achieves **89.90%** accuracy (only 0.20% drop from FP32 Student) in **118.77 MB** (**3.52x smaller** than Teacher), **13.41 ms** median latency (**9.75x faster**), and **71.30 smp/s** throughput (**10.21x higher**).

---

## 5. Constraint-Aware Selector & Independent Evaluation

### 5.1 NLP Task Classifier
- **Architecture**: TF-IDF (`ngram_range=(1, 2)`) + Logistic Regression (`C=2.0`).
- **Measured Performance**: Trained on 200 descriptions and evaluated on 40 held-out descriptions across 5 NLP tasks (`intent_classification`, `sentiment_analysis`, `summarization`, `question_answering`, `translation`), achieving **97.50% test accuracy**.

### 5.2 Independent Selector Evaluation (40 Scenarios)
To avoid circular evaluation (where the scorer is merely graded against its own weights), expected labels in `tests/evaluate_selector.py` were defined using **fixed, domain-driven rules** written independently of the scoring function:
1. **Strict Feasibility**: Any model exceeding `max_latency_ms` (measured at $p_{95}$) or `max_memory_mb` is disqualified; if none fit, expect `"no_fit"`.
2. **Fastest Preset**: Expect the lowest-$p_{95}$ feasible model (`baseline_distilbert_onnx_int8`, `21.18 ms`).
3. **Edge Preset**: Expect the smallest-disk-size feasible model (`student_distilled_onnx_int8`, `118.77 MB`).
4. **Balanced Preset**: Expect the Pareto-optimal model with $>91\%$ accuracy and $\sim 21\text{ ms}$ $p_{95}$ latency (`baseline_distilbert_onnx_int8`, `91.33%` acc).
5. **Max-Accuracy Preset**: Expect the strictly highest-accuracy model (`teacher_bert_onnx_fp32`, `93.15%`).

**Evaluation Results on Updated Registry:**
- **Top-1 Agreement:** **75.0% (30 / 40 scenarios)**
- **Top-3 Agreement:** **100.0% (40 / 40 scenarios)**

**Analysis of the 10 Top-1 Disagreements:**  
- **3 `edge` scenarios (`< 135–140 MB`)**: Both `student_distilled_onnx_int8` (`118.77 MB`, `89.90%`) and `baseline_distilbert_onnx_int8` (`132.36 MB`, `91.33%`) fit; the weighted scorer preferred `baseline_distilbert_onnx_int8` for its `+1.43%` higher accuracy and slightly lower $p_{95}$ latency, while our strict "smallest disk size" rule expected `student_distilled_onnx_int8`.
- **7 `max_accuracy` scenarios**: Our independent rule expected `teacher_bert_onnx_fp32` (`93.15%`), whereas the scorer ranked `teacher_bert_onnx_int8` (`92.70%`) #1 and `teacher_bert_onnx_fp32` #2 because `0.45%` accuracy difference was outweighed by `2.4x` smaller size and `1.6x` faster latency under `max_accuracy` weights (`w_acc=0.70`). This confirms the evaluation is genuinely non-circular.

---

## 6. Interactive Deployment & Banking77 Chatbot

The Streamlit web application (`streamlit_app.py` ➔ `app/streamlit_app.py`) was engineered for lightweight cloud deployment:
- **Split Dependencies**: `requirements.txt` contains only UI, routing, and ONNX runtime packages (~150 MB, zero PyTorch overhead) to stay within Streamlit Community Cloud's free-tier memory limits, while `requirements-train.txt` isolates training/export dependencies.
- **Honest Cloud Fallback**: When large `.onnx` binary files are absent (as on Streamlit Cloud due to `.gitignore`), the app never fabricates predictions—it clearly informs the user and displays real benchmarked latency from `registry.json`.
- **Banking77 Support Chatbot**: Added an interactive conversational assistant (`app/banking_intents.py`) mapping predicted class indices across all 77 Banking77 categories to contextual customer support responses with real-time latency and confidence badges.

---

## 7. Deployment Playbook

| Target Environment | Recommended Variant | Expected $p_{95}$ Latency | Disk Size | Rationale |
| :--- | :--- | :---: | :---: | :--- |
| **Edge / Mobile / Kiosk (< 125 MB)** | `student_distilled_onnx_int8` | 21.57 ms | 118.77 MB | Smallest model (3.52x compression), 400.06 MB peak RSS, 89.90% accuracy. |
| **Low-Latency CPU API (< 25 ms SLA)** | `baseline_distilbert_onnx_int8` | 21.18 ms | 132.36 MB | Lowest $p_{95}$ latency (21.18 ms), 91.33% accuracy, 54.32 smp/s throughput. |
| **Balanced Server CPU (< 60 ms SLA)** | `teacher_bert_onnx_int8` | 53.99 ms | 173.16 MB | 92.70% accuracy in 173.16 MB (2.41x compression vs. FP32 Teacher). |
| **Max Accuracy CPU Server** | `teacher_bert_onnx_fp32` | 86.76 ms | 417.99 MB | Peak accuracy (**93.15%**) with zero quantization drop and 2.2x speedup vs. PyTorch. |

---

## 8. Limitations & Future Work

1. **Single-Seed Ablation**: Distillation ablation experiments ran with one seed (`42`), so small deltas (`-0.13%` to `-0.55%`) lie within normal training variance.
2. **Single-Machine CPU Scope**: All latency and memory figures were measured on one laptop CPU (`AMD Ryzen 3 7320U`); absolute numbers will differ on server Xeons, ARM chips, or GPUs, though relative speedups remain representative.
3. **Static Batch=1 in Re-Exported INT8 ONNX**: The Kaggle PyTorch 2.6+ ONNX exporter specialized `LayerNormalization` to `batch_size=1` in the final INT8 binaries (`compress/export_onnx.py` has now been patched with `dynamo=False` and `batch_size=2` dummy inputs for future exports).
4. **Synthetic Task Classifier Corpus**: The 5-class NLP task classifier was trained on 200 curated synthetic prompt descriptions rather than production user traffic logs.
5. **CPU-Only Inference Profiling**: GPU throughput and FP16 TensorRT execution were not benchmarked in this phase.
