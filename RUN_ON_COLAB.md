# How to Run the Full & Fair Training Pipeline (Colab / Kaggle)

Since heavy BERT fine-tuning cannot run on a laptop CPU (`AMD Ryzen 3 7320U`), use a free GPU on **Google Colab** or **Kaggle** (`GPU T4 x2` + `Internet: On`).

---

## Fair 6-Epoch Re-Run Plan (Step 2)

To make the Student vs. Teacher comparison completely fair:
1. **Same Epochs & Seed**: Train the 4-layer Student (`layers [0, 3, 6, 9]`) for **6 epochs** (matching the Teacher's 6 epochs) with and without distillation, using the same seed (`42`) and `lr=3.5e-5`.
2. **Dynamic ONNX Export & 8-bit Quantization**: Re-export 32-bit (FP32) ONNX with `dynamo=False` and quantize to 8-bit (INT8).
3. **3x Repeated CPU Benchmark**: After downloading the models locally, run the benchmark **3 times** on the host CPU to record the **mean and standard deviation** of `p50` and `p95` latency before updating `registry.json`, charts, and `reports/report.md`.
4. **Optional 8-Layer Student**: Train an 8-layer student (`layers [0, 2, 3, 5, 6, 8, 9, 11]`) for 6 epochs, export to 32-bit ONNX and 8-bit INT8, and add to `registry.json` only after all metrics are measured.

---

## Step-by-Step Instructions

1. Open [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb) in [Google Colab](https://colab.research.google.com/github/Dhanuskarthi/Natural-Language-Processing/blob/main/notebooks/colab_training.ipynb) or import it into [Kaggle](https://www.kaggle.com/code).
2. Enable **T4 GPU** (and **Internet: On** if using Kaggle).
3. Run all cells (~12–15 minutes).
4. Download the smaller bundles (`results_only.zip`, `onnx_int8.zip`, `onnx_fp32.zip`) using the `FileLink` cell and extract them into your project root.
5. On your local laptop, run the 3-repeat benchmark and regenerate charts:
   ```powershell
   .venv\Scripts\python.exe -m benchmark.run_benchmark
   .venv\Scripts\python.exe -m benchmark.plot_results
   ```
