# CompressRoute: Model Compression, Benchmarking, and Intent Routing

CompressRoute compares **32-bit (FP32)** and **8-bit (INT8)** transformer models on Banking77 intent classification (77 banking intents, 3,080 test queries) and recommends the best model for your speed, size, and hardware limits inside an interactive Streamlit app.

---

## What It Does

1. **Compresses and Compares Models**: Benchmarks 9 variants across 12-layer `bert-base-uncased` (Teacher), 6-layer `distilbert-base-uncased` (Baseline), and a 4-layer Student in both **32-bit (FP32)** and **8-bit (INT8)** ONNX formats.
2. **Constraint-Aware Model Selector**: Reads plain-English requirements (e.g., `"bank chatbot, CPU only, under 25 ms"`), detects the NLP task, filters out models that miss latency/size limits, highlights the Pareto frontier, and explains each pick in simple words.
3. **Interactive Dashboard & Banking77 Chatbot**: Includes a **Recommend** tab, **32-bit vs 8-bit** comparison charts, **Pareto Charts**, a **Banking77 Support Chatbot** (with a live 32-bit vs 8-bit Compare toggle), and SQLite feedback logging.

---

## Results Table: 32-bit (FP32) vs 8-bit (INT8)

All accuracies were measured on the **3,080-sample Banking77 test set**; latencies and sizes were measured on an **AMD Ryzen 3 7320U CPU** (4 threads, batch size 1):

| Model Variant | Format & Precision | Test Accuracy | Size (MB) | BS=1 $p_{50}$ (ms) | BS=1 $p_{95}$ (ms) | Throughput (smp/s) | Speedup vs PyTorch 32-bit ($p_{50}$) | Speedup vs ONNX 32-bit ($p_{50}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BERT-base Teacher** | PyTorch 32-bit (FP32) | 93.15% | 417.89 | 130.73 | 190.70 | 6.98 | 1.00x | — |
| **BERT-base Teacher** | ONNX 32-bit (FP32) | 93.15% | 417.99 | 67.00 | 86.76 | 14.63 | 1.95x | 1.00x |
| **BERT-base Teacher** | ONNX 8-bit (INT8) | 92.70% | 173.16 | 38.75 | 53.99 | 24.79 | 3.37x | 1.73x |
| **DistilBERT Baseline** | PyTorch 32-bit (FP32) | 91.95% | 255.65 | 93.32 | 120.59 | 10.16 | 1.40x | — |
| **DistilBERT Baseline** | ONNX 32-bit (FP32) | 91.95% | 255.70 | 50.47 | 112.00 | 16.27 | 2.59x | 1.33x |
| **DistilBERT Baseline** | ONNX 8-bit (INT8) | 91.33% | 132.36 | 18.58 | **21.18** | 54.32 | 7.04x | 3.61x |
| **Student 4-Layer** | PyTorch 32-bit (FP32) | 90.10% | 201.57 | 37.07 | 43.04 | 26.70 | 3.53x | 1.81x |
| **Student 4-Layer** | ONNX 32-bit (FP32) | 90.10% | 201.61 | 21.45 | 22.50 | 47.94 | 6.09x | 3.12x |
| **Student 4-Layer** | ONNX 8-bit (INT8) | 89.90% | **118.77** | **13.41** | 21.57 | **71.30** | **9.75x** | **5.00x** |

---

## How to Run Locally

```bash
# 1. Clone and create virtual environment
git clone https://github.com/Dhanuskarthi/Natural-Language-Processing.git
cd Natural-Language-Processing
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)

# 2. Install lightweight app dependencies (no PyTorch required)
pip install -r requirements.txt

# 3. Launch the Streamlit app (one command)
python -m streamlit run streamlit_app.py
```

### Live Cloud Models (Hugging Face Hub)
The 8-bit (INT8) ONNX models and `tokenizer.json` files are hosted publicly at [`Dhanuskarthi/compressroute-models`](https://huggingface.co/Dhanuskarthi/compressroute-models) and verified against [`app/model_manifest.json`](app/model_manifest.json) (SHA-256). On Streamlit Cloud, `HF_REPO_ID = "Dhanuskarthi/compressroute-models"` is configured in Secrets; if download fails or `HF_REPO_ID` is unset, the Chatbot falls back cleanly to keyword matching in `demo mode (no model loaded)`.

### App Tabs
- **Recommend**: Enter your constraints, view parsed chips, Top-3 cards, or closest fallback if no model fits.
- **32-bit vs 8-bit**: Side-by-side table and grouped bar charts comparing FP32 vs INT8.
- **Chatbot**: Live Banking77 intent chat with top-3 disambiguation (`< 50%` confidence) and a 32-bit vs 8-bit Compare toggle.
- **Charts**: Interactive Plotly Accuracy vs $p_{95}$ Latency scatter plot with Pareto frontier.
- **About and Limits**: Project summary, known limitations, and SQLite feedback table.

*(To capture screenshots of each tab for your slides, run `python -m streamlit run streamlit_app.py` and open `http://localhost:8501`.)*

---

## How to Retrain

Heavy GPU training runs on Google Colab or Kaggle using `requirements-train.txt`. See [`RUN_ON_COLAB.md`](RUN_ON_COLAB.md) and [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb).

```bash
pip install -r requirements-train.txt
python -m pytest tests -q
```

---

## Known Limitations

- **Single Laptop CPU**: All latency and memory figures were measured on one laptop CPU (`AMD Ryzen 3 7320U`, 4 threads).
- **Noisy Latency**: Single-run latency has normal CPU jitter (`21.18 ms` vs `21.57 ms` $p_{95}$).
- **Unequal Epochs**: Teacher and DistilBERT trained for 6 epochs, while the 4-layer Student trained for 4 epochs.
- **DistilBERT INT8 vs Student INT8**: DistilBERT 8-bit (`91.33%`) outperforms Student 8-bit (`89.90%`) at similar $p_{95}$ speed.
- **Selector Evaluation**: Expected labels in `tests/evaluate_selector.py` are rule-based checks, not a blind independent benchmark.

---

## Team Roles (Team of 2)

- **Dhanuskarthi**: Model training, distillation, ONNX export, INT8 quantization, benchmarking pipeline, and Hugging Face Hub integration.
- **Kishore**: Selector engine (task classifier, constraint parser, Pareto scoring), Streamlit UI, Banking77 chatbot, testing, and documentation.

---

## Reports & Data
- [Technical Report](reports/report.md)
- [Review 1 Summary (32-bit vs 8-bit)](docs/REVIEW1.md)
- [Model Registry](benchmark/results/registry.json)
