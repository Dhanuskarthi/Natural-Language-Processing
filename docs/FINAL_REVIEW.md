# CompressRoute — Final Review Documentation

**Team:** Dhanuskarthi & Kishore  
**Live App:** [compressroute.streamlit.app](https://compressroute.streamlit.app/)  
**Landing Page (GitHub Pages):** [dhanuskarthi.github.io/Natural-Language-Processing](https://dhanuskarthi.github.io/Natural-Language-Processing/)  
**Models:** [Dhanuskarthi/compressroute-models](https://huggingface.co/Dhanuskarthi/compressroute-models)  

---

## 1. Problem, Goal & Dataset

Large transformer models like BERT achieve strong accuracy on banking customer support, but their 32-bit (FP32) weights are too big (417.89 MB) and too slow (130.73 ms $p_{50}$ / 190.70 ms $p_{95}$) for cheap CPU servers or mobile devices.

**Goal:** Shrink and speed up BERT for 77-class banking intent classification, measure both **32-bit (FP32)** and **8-bit (INT8)** versions fairly on a real CPU, and build a simple app where users can try the chatbot or find the right model for their speed and size limits.

**Dataset (`PolyAI/banking77`):**
- **77 intents** (lost card, transfer timing, PIN reset, exchange rates, etc.)
- **9,002 train / 1,001 validation / 3,080 test samples** (test set has 40 samples per intent).

---

## 2. Method

```mermaid
flowchart LR
    D["Banking77 (9,002 / 1,001 / 3,080)"] --> T["BERT-base Teacher (12L, 6 ep)"]
    D --> B["DistilBERT Baseline (6L, 6 ep)"]
    T --> S["4-Layer Student (layers 0,3,6,9, 4 ep)"]
    T --> ONNX["ONNX 32-bit Export (opset 17)"]
    B --> ONNX
    S --> ONNX
    ONNX --> INT8["ONNX 8-bit Dynamic Quantization"]
    INT8 --> BM["CPU Benchmark (AMD Ryzen 3 7320U, 4 threads, BS=1)"]
    BM --> REG["benchmark/results/registry.json"]
    REG --> SEL["Model Chooser (Task + Limits + Pareto)"]
    SEL --> APP["Streamlit App (Chatbot, Find a model, 32-bit vs 8-bit)"]
```

1. **Teacher & Baseline**: Fine-tuned `bert-base-uncased` (12 layers) and `distilbert-base-uncased` (6 layers) for 6 epochs at `lr=3.5e-5` on Tesla T4 GPU.
2. **4-Layer Student**: Initialized from teacher layers `[0, 3, 6, 9]` and trained for 4 epochs (`lr=3.5e-5`, seed `42`).
3. **ONNX 32-bit Export**: Exported PyTorch models to ONNX FP32 (`max_output_diff < 1e-4`, e.g., `4.29e-06` for Teacher).
4. **8-bit Dynamic Quantization**: Applied ONNX Runtime `quantize_dynamic` (`QUInt8`/`QInt8`).
5. **CPU Benchmark**: Measured `p50`, `p95`, `p99` latency, throughput, and peak RSS memory on **AMD Ryzen 3 7320U** (4 threads, batch size 1, `seq_len=32`, 20 warm-up + 100 timed runs for ONNX).

---

## 3. Results Table (From `benchmark/results/registry.json`)

| Model | Precision | Accuracy | Size (MB) | $p_{50}$ (ms) | $p_{95}$ (ms) | Throughput (smp/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BERT-base Teacher (PyTorch)** | 32-bit (FP32) | 93.15% | 417.89 | 130.73 | 190.70 | 6.98 |
| **BERT-base Teacher (ONNX)** | 32-bit (FP32) | 93.15% | 417.99 | 67.00 | 86.76 | 14.63 |
| **BERT-base Teacher (ONNX)** | 8-bit (INT8) | 92.70% | 173.16 | 38.75 | 53.99 | 24.79 |
| **DistilBERT Baseline (PyTorch)** | 32-bit (FP32) | 91.95% | 255.65 | 93.32 | 120.59 | 10.16 |
| **DistilBERT Baseline (ONNX)** | 32-bit (FP32) | 91.95% | 255.70 | 50.47 | 112.00 | 16.27 |
| **DistilBERT Baseline (ONNX)** | 8-bit (INT8) | 91.33% | 132.36 | 18.58 | 21.18 | 54.32 |
| **Student 4-Layer (PyTorch)** | 32-bit (FP32) | 90.10% | 201.57 | 37.07 | 43.04 | 26.70 |
| **Student 4-Layer (ONNX)** | 32-bit (FP32) | 90.10% | 201.61 | 21.45 | 22.50 | 47.94 |
| **Student 4-Layer (ONNX)** | 8-bit (INT8) | 89.90% | 118.77 | 13.41 | 21.57 | 71.30 |

**Conclusion (32-bit vs 8-bit in simple words):**  
Converting weights from 32-bit decimals to 8-bit whole numbers cuts disk size by **41%–59%** and makes CPU inference **1.7x to 5.0x faster** than ONNX 32-bit (and up to **9.75x faster** than PyTorch 32-bit), while losing **less than 0.65 percentage points** of accuracy.

---

## 4. Model Chooser

- **Task Finder**: TF-IDF + Logistic Regression trained on 200 synthetic descriptions (97.50% test accuracy on 40 test phrases across 5 NLP tasks).
- **Constraint Parser**: Regex rules extracting hardware (`CPU`, `Edge`, `GPU`), max latency (ms), and max size (MB).
- **Scoring & Pareto**: Filters out models violating hard limits, finds non-dominated Pareto models, and scores candidates using goal weights (`Balanced`, `Fastest`, `Most accurate`, `Smallest`).
- **Evaluation**: Tested on 40 scenarios in `tests/evaluate_selector.py` (**75.0% Top-1**, **100.0% Top-3**). *Honest note: expected labels were written after inspecting the registry and preset behavior, so this is a sanity check rather than an independent blind benchmark.*

---

## 5. Trial and Error

1. **First Full Run Under-Trained (77.73%)**: Training BERT-base for 3 epochs at `lr=2e-5` (843 steps) was too short for 77 fine-grained intents.
2. **Retrained 6 Epochs to 93.15%**: Increasing to 6 epochs at `lr=3.5e-5` raised BERT Teacher to **93.15%** and DistilBERT to **91.95%**.
3. **Distillation Gave No Clear Gain**: On the 4-epoch student, distillation (`90.10%` at `T=2.0, alpha=0.5`) did not beat training without distillation (`90.23%`). The real benefit of the 4-layer student is its small **118.77 MB** size and speed, not distillation.
4. **DistilBERT 8-bit Beats Student 8-bit**: DistilBERT INT8 achieves **91.33%** vs Student INT8's **89.90%** at nearly the same speed (`21.18 ms` vs `21.57 ms` $p_{95}$).

---

## 6. Known Limitations & Future Work

**Limitations:**
- Benchmarked on a single laptop CPU (`AMD Ryzen 3 7320U`, 4 threads) with single-run latency noise.
- Unequal training epochs (Teacher/DistilBERT 6 epochs vs Student 4 epochs).
- Selector evaluation labels are not fully independent.
- The chatbot can be confidently wrong on tricky phrasing (which is why we show the **"Other possible meanings"** top-3 expander and `< 50%` disambiguation).

**Future Work:**
- Re-train the 4-layer student for a fair **6 epochs** with and without distillation (same seed).
- Repeat the CPU benchmark **3 times** to report latency mean and standard deviation.
- Train an **8-layer student** (`layers [0, 2, 3, 5, 6, 8, 9, 11]`) and expand to more banking intents or languages.
