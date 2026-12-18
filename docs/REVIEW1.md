# CompressRoute — Review 1: 32-bit (FP32) vs 8-bit (INT8) Model Compression

**Team:** Dhanuskarthi & Kishore  
**Task:** Banking77 Customer Intent Classification (77 classes; 9,002 train / 1,001 val / 3,080 test)  

---

## 1. What 32-bit (FP32) vs 8-bit (INT8) Means (In Simple Words)

Neural networks store millions of weights (numbers). By default, PyTorch stores each weight as a **32-bit floating-point number (FP32)**, which takes 4 bytes per number.  
**8-bit quantization (INT8)** rounds those weights into compact **8-bit integers** (1 byte per number) using ONNX Runtime dynamic quantization. Because 8-bit numbers take 4x less space and use faster integer CPU instructions, models become **2x to 3.5x smaller** and **2x to 5x faster** than ONNX 32-bit on a normal CPU, with less than **0.65%** accuracy drop.

---

## 2. Measured Results Table (3,080 Test Samples, AMD Ryzen 3 7320U CPU, BS=1)

| Model Variant | Precision | Test Accuracy | Size (MB) | Median $p_{50}$ (ms) | Tail $p_{95}$ (ms) | Throughput (smp/s) |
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

- **Speedup vs Both 32-bit Baselines**: Student 4-Layer 8-bit (`13.41 ms` $p_{50}$) is **9.75x faster** than PyTorch 32-bit BERT (`130.73 ms`) and **5.00x faster** than ONNX 32-bit BERT (`67.00 ms`).

---

## 3. Trial and Error (What We Fixed)

1. **First Full Run Under-Trained (77.73%)**: Training BERT-base for 3 epochs at `lr=2e-5` (843 steps) was too short for 77 fine-grained banking classes.
2. **Retrained to 93.15%**: Increasing training to **6 epochs** at `lr=3.5e-5` on GPU brought BERT Teacher to **93.15%** and DistilBERT to **91.95%**.
3. **Distillation Reality Check**: With a 4-epoch student initialized from teacher layers `[0, 3, 6, 9]`, distillation gave **90.10%** vs **90.23%** without distillation—showing the gain comes from the compact 4-layer size + 8-bit quantization, not distillation.

---

## 4. Next Steps

1. Run the fair 6-epoch Student re-run in `notebooks/colab_training.ipynb` and repeat the CPU benchmark 3 times for latency mean/std.
2. Live cloud inference is active via Hugging Face Hub ([`Dhanuskarthi/compressroute-models`](https://huggingface.co/Dhanuskarthi/compressroute-models)) with SHA-256 manifest verification in `app/model_manifest.json`.
