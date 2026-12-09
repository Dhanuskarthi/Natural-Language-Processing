# CompressRoute: Model Compression, Benchmarking, and Model Selector

**Authors:** Dhanuskarthi & Kishore  
**Task:** Banking77 Intent Classification (77 intents; 9,002 train / 1,001 val / 3,080 test)  
**Training Hardware:** NVIDIA Tesla T4 GPU (Kaggle)  
**Benchmarking Hardware:** AMD Ryzen 3 7320U (4 Physical Cores, 8 Logical Cores, 4 Pinned Threads, 15.2 GB RAM, Windows 11)  

---

## 1. Executive Summary

Large transformer models like BERT achieve high accuracy (93.15%) on 77-class banking intent classification, but their 32-bit (FP32) weights are large (417.89 MB) and slow on a standard CPU.

**CompressRoute** tests 9 model variants across three model sizes (12-layer BERT Teacher, 6-layer DistilBERT, and a 4-layer Student) in both **32-bit (FP32)** and **8-bit (INT8)** formats, and provides a Streamlit app to help users pick the best model for their speed, size, and accuracy limits.

All numbers in this report come directly from `benchmark/results/*.json` and `benchmark/results/*.csv`.

---

## 2. Dataset (Banking77)

Using `compress/data_utils.py` (seed `42`), the Banking77 dataset was split into:

| Split | Samples | Classes | Median Words ($p_{50}$) | 95th Percentile Words ($p_{95}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 9,002 | 77 | 10.0 | 29.9 |
| **Validation** | 1,001 | 77 | 10.0 | 29.0 |
| **Test** | 3,080 | 77 | 9.0 | 24.0 |

---

## 3. Knowledge Distillation & Ablation Study

A 4-layer student was initialized from teacher layers `[0, 3, 6, 9]` and trained for 4 epochs (`lr=3.5e-5`, seed `42`) with Cross-Entropy (CE) and KL-divergence loss:

| Experiment | Temperature ($T$) | Alpha ($\alpha$) | Val Acc | Test Acc | Test Macro-F1 | Delta vs. No-Distill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `student_no_distill` (CE only) | 1.0 | 1.0 | 90.21% | 90.23% | 90.21% | 0.00% |
| `distill_T2_a0.5` | 2.0 | 0.5 | 89.11% | 90.10% | 90.07% | -0.13% |
| `distill_T3_a0.5` | 3.0 | 0.5 | 89.41% | 89.68% | 89.59% | -0.55% |
| `distill_T4_a0.3` | 4.0 | 0.3 | 89.11% | 89.84% | 89.78% | -0.39% |

**Honest Finding:**  
Distillation gave **no clear accuracy gain** over training the 4-layer student with standard Cross-Entropy alone (**90.10%** with distillation vs. **90.23%** without it, a `-0.13%` difference within single-seed noise). The main benefit of the 4-layer student is its **small size** (**118.77 MB** in 8-bit INT8) and fast speed, not distillation.

---

## 4. 32-bit (FP32) vs 8-bit (INT8) Benchmark Matrix

All accuracies were measured on the **3,080-sample Banking77 test set**. Latencies and memory were measured on the host laptop CPU (`AMD Ryzen 3 7320U`, 4 threads, `seq_len=32`, batch size 1):

| Model Variant | Format & Precision | Test Acc | Macro-F1 | Size (MB) | Compression | Peak RSS (MB) | BS=1 $p_{50}$ (ms) | BS=1 $p_{95}$ (ms) | BS=1 Thr (smp/s) | Pareto Optimal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BERT-base Teacher (PyTorch)** | PyTorch 32-bit (FP32) | **93.15%** | **93.15%** | 417.89 | 1.00x | 529.29 | 130.73 | 190.70 | 6.98 | Yes |
| **BERT-base Teacher (ONNX)** | ONNX 32-bit (FP32) | **93.15%** | **93.15%** | 417.99 | 1.00x | 857.43 | 67.00 | 86.76 | 14.63 | Yes |
| **BERT-base Teacher (ONNX)** | ONNX 8-bit (INT8) | 92.70% | 92.71% | 173.16 | 2.41x | 458.71 | 38.75 | 53.99 | 24.79 | Yes |
| **DistilBERT Baseline (PyTorch)** | PyTorch 32-bit (FP32) | 91.95% | 91.95% | 255.65 | 1.63x | 533.80 | 93.32 | 120.59 | 10.16 | No |
| **DistilBERT Baseline (ONNX)** | ONNX 32-bit (FP32) | 91.95% | 91.95% | 255.70 | 1.63x | 496.66 | 50.47 | 112.00 | 16.27 | No |
| **DistilBERT Baseline (ONNX)** | ONNX 8-bit (INT8) | 91.33% | 91.36% | 132.36 | 3.16x | 413.80 | 18.58 | **21.18** | 54.32 | Yes |
| **Student 4-Layer (PyTorch)** | PyTorch 32-bit (FP32) | 90.10% | 90.07% | 201.57 | 2.07x | 475.65 | 37.07 | 43.04 | 26.70 | No |
| **Student 4-Layer (ONNX)** | ONNX 32-bit (FP32) | 90.10% | 90.07% | 201.61 | 2.07x | 635.14 | 21.45 | 22.50 | 47.94 | No |
| **Student 4-Layer (ONNX)** | ONNX 8-bit (INT8) | 89.90% | 89.88% | **118.77** | **3.52x** | **400.06** | **13.41** | 21.57 | **71.30** | Yes |

### Speedup Comparison (Two Baselines)
To be completely fair, we compare **8-bit (INT8)** against **both** 32-bit (FP32) baselines:
- **Student 4-Layer 8-bit (INT8) (`13.41 ms` $p_{50}$, `21.57 ms` $p_{95}$):**
  - vs. **PyTorch 32-bit (FP32) BERT Teacher**: **9.75x faster** at $p_{50}$ (`130.73` vs `13.41 ms`), **8.84x faster** at $p_{95}$ (`190.70` vs `21.57 ms`), **10.21x** higher throughput, and **3.52x** smaller.
  - vs. **ONNX 32-bit (FP32) BERT Teacher**: **5.00x faster** at $p_{50}$ (`67.00` vs `13.41 ms`), **4.02x faster** at $p_{95}$ (`86.76` vs `21.57 ms`), and **4.87x** higher throughput.
- **DistilBERT 8-bit (INT8) (`18.58 ms` $p_{50}$, `21.18 ms` $p_{95}$):**
  - vs. **PyTorch 32-bit (FP32) BERT Teacher**: **7.04x faster** at $p_{50}$ (`130.73` vs `18.58 ms`), **9.00x faster** at $p_{95}$ (`190.70` vs `21.18 ms`), and **3.16x** smaller.
  - vs. **ONNX 32-bit (FP32) BERT Teacher**: **3.61x faster** at $p_{50}$ (`67.00` vs `18.58 ms`), and **4.10x faster** at $p_{95}$ (`86.76` vs `21.18 ms`).

### Trade-Off & Scaling Charts
- ![Trade-Off Chart](tradeoff_accuracy_latency.png)
- ![Batch Scaling](batch_scaling_latency.png)
- ![Throughput Scaling](throughput_scaling.png)

---

## 5. Model Selector & Evaluation

- **Task Classifier**: TF-IDF + Logistic Regression trained on 200 synthetic task descriptions and tested on 40 descriptions (**97.50% test accuracy** across 5 NLP tasks).
- **Selector Evaluation (40 Scenarios)**: Tested in `tests/evaluate_selector.py` against rule-based expected labels, achieving **75.0% Top-1 agreement (30/40)** and **100.0% Top-3 agreement (40/40)**.

---

## 6. Known Limitations

1. **Single Laptop CPU**: All latency and memory numbers were measured on one laptop CPU (`AMD Ryzen 3 7320U`, 4 pinned threads). Server CPUs or GPUs will have different absolute speeds.
2. **Noisy Latency**: Each latency number comes from a single benchmark run (100 timed passes at BS=1), so small differences like `21.18 ms` vs `21.57 ms` $p_{95}$ can reflect normal CPU jitter rather than a true speed difference.
3. **Unequal Training Epochs**: The Teacher and DistilBERT models trained for **6 epochs**, while the 4-layer Student trained for **4 epochs**.
4. **DistilBERT INT8 Beats Student INT8**: `DistilBERT 8-bit (INT8)` achieves **91.33%** accuracy compared to **89.90%** for `Student 4-Layer 8-bit (INT8)` at nearly identical $p_{95}$ latency (`21.18 ms` vs `21.57 ms`), costing only `13.59 MB` more disk space.
5. **Selector Expected Labels Are Not Fully Independent**: The expected labels in `tests/evaluate_selector.py` were updated after inspecting the new 93.15% registry and preset behavior, so the 75% Top-1 agreement should be treated as a sanity check rather than an independent blind benchmark.
6. **Static Batch=1 in Re-Exported INT8 ONNX**: The Kaggle PyTorch 2.6+ ONNX exporter specialized `LayerNormalization` to `batch_size=1` in the final INT8 files (`compress/export_onnx.py` has now been patched with `dynamo=False` and `batch_size=2` dummy inputs for future exports).
