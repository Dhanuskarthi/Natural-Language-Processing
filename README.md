# CompressRoute

CompressRoute compresses large BERT language models from 32-bit (FP32) down to smaller, faster 8-bit (INT8) ONNX models on the Banking77 customer intent dataset (77 intents, 3,080 test queries), measures their real CPU speed, size, and accuracy, and helps users pick the best model for their limits inside a clean 3-tab Streamlit app.

**Live App:** [compressroute.streamlit.app](https://compressroute.streamlit.app/)  
**Landing Page (GitHub Pages):** [dhanuskarthi.github.io/Natural-Language-Processing](https://dhanuskarthi.github.io/Natural-Language-Processing/)

---

## Architecture

```mermaid
flowchart LR
    D["Banking77 Data<br/>(9,002 / 1,001 / 3,080)"] --> FT["Fine-tune<br/>BERT & DistilBERT (6 ep)"]
    FT --> KD["Distill<br/>4-Layer Student (4 ep)"]
    FT --> EX["ONNX 32-bit Export"]
    KD --> EX
    EX --> Q["8-bit Dynamic<br/>Quantization"]
    Q --> BM["CPU Benchmark<br/>(Ryzen 3 7320U, BS=1)"]
    BM --> REG["registry.json"]
    REG --> SEL["Model Chooser<br/>(Task + Limits + Pareto)"]
    HF["Hugging Face Hub<br/>Dhanuskarthi/compressroute-models"] --> APP["Streamlit App<br/>(3 Tabs)"]
    SEL --> APP
```

---

## The 3 App Tabs

1. **Chatbot** (default): Ask banking questions across 77 intents, test small talk, see top-3 disambiguation when confidence is below 50%, and flip **Compare 32-bit vs 8-bit** side by side.
2. **Find a model**: Type what you need (or click **Fast on a CPU**, **Small for a phone**, **Most accurate**), adjust **More options**, and see the **Best match** card in plain words.
3. **32-bit vs 8-bit**: Compare all 6 ONNX models side by side (best accuracy, size, and speed marked) with a grouped bar chart (`Size`, `Speed`, `Accuracy`) and expanders for the full 9-model table and Pareto chart.

At the bottom of the page, **About this project, limits and feedback** holds the project summary, known limitations, SQLite thumbs up/down counts, and a 20-sample **Evaluate** tool.

---

## Results Table: 32-bit (FP32) vs 8-bit (INT8)

All accuracies were measured on the **3,080-sample Banking77 test set**; latencies and sizes were measured on an **AMD Ryzen 3 7320U CPU** (4 threads, batch size 1):

| Model | Format & Precision | Accuracy | Size (MB) | Time per question $p_{50}$ (ms) | $p_{95}$ (ms) | Speedup vs PyTorch 32-bit ($p_{50}$) | Speedup vs ONNX 32-bit ($p_{50}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BERT-base Teacher** | PyTorch 32-bit (FP32) | 93.15% | 417.89 | 130.73 | 190.70 | 1.00x | — |
| **BERT-base Teacher** | ONNX 32-bit (FP32) | 93.15% | 417.99 | 67.00 | 86.76 | 1.95x | 1.00x |
| **BERT-base Teacher** | ONNX 8-bit (INT8) | 92.70% | 173.16 | 38.75 | 53.99 | 3.37x | 1.73x |
| **DistilBERT Baseline** | PyTorch 32-bit (FP32) | 91.95% | 255.65 | 93.32 | 120.59 | 1.40x | — |
| **DistilBERT Baseline** | ONNX 32-bit (FP32) | 91.95% | 255.70 | 50.47 | 112.00 | 2.59x | 1.33x |
| **DistilBERT Baseline** | ONNX 8-bit (INT8) | 91.33% | 132.36 | 18.58 | 21.18 | 7.04x | 3.61x |
| **Student 4-Layer** | PyTorch 32-bit (FP32) | 90.10% | 201.57 | 37.07 | 43.04 | 3.53x | 1.81x |
| **Student 4-Layer** | ONNX 32-bit (FP32) | 90.10% | 201.61 | 21.45 | 22.50 | 6.09x | 3.12x |
| **Student 4-Layer** | ONNX 8-bit (INT8) | 89.90% | 118.77 | 13.41 | 21.57 | 9.75x | 5.00x |

---

## How to Run Locally

```bash
git clone https://github.com/Dhanuskarthi/Natural-Language-Processing.git
cd Natural-Language-Processing
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

### How Models Load from Hugging Face
The 8-bit (INT8) ONNX models and `tokenizer.json` files are hosted publicly at [`Dhanuskarthi/compressroute-models`](https://huggingface.co/Dhanuskarthi/compressroute-models) and verified against SHA-256 checksums in [`app/model_manifest.json`](app/model_manifest.json). On first run in Streamlit Cloud, `app/inference.py` downloads and caches them with `st.cache_resource` using `onnxruntime` and a lightweight tokenizer (no PyTorch required). If download fails, the app falls back to `Demo mode (no model loaded)`.

### How to Retrain
See [`RUN_ON_COLAB.md`](RUN_ON_COLAB.md) and [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb) using `requirements-train.txt`.

---

## Team of Two & Roles

- **Dhanuskarthi**: Model training, distillation, ONNX export, 8-bit quantization, CPU benchmarking, and Hugging Face Hub hosting.
- **Kishore**: Model chooser (task classifier, constraint parser, Pareto scoring), Streamlit UI, Banking77 chatbot, automated tests, and documentation.

---

## Known Limitations

- **Single Laptop CPU**: All latency and memory figures were measured on one laptop CPU (`AMD Ryzen 3 7320U`, 4 threads).
- **Noisy Latency**: Single-run latency has normal CPU jitter (`21.18 ms` vs `21.57 ms` $p_{95}$).
- **Unequal Epochs**: Teacher and DistilBERT trained for 6 epochs, while the 4-layer Student trained for 4 epochs.
- **DistilBERT INT8 vs Student INT8**: DistilBERT 8-bit (`91.33%`) outperforms Student 8-bit (`89.90%`) at similar speed.
- **Selector Evaluation**: Expected labels in `tests/evaluate_selector.py` were written after seeing the results, not as a blind benchmark.

---

## Screenshots

### 1. Banking Support Chatbot (Live ONNX 8-bit Inference)
![Banking Support Chatbot](docs/screenshots/01_chatbot.png)

### 2. Find a Model (Constraint-Based Recommendation)
![Find a Model Tab](docs/screenshots/02_find_model.png)

### 3. 32-bit vs 8-bit Comparison
![32-bit vs 8-bit Tab](docs/screenshots/03_compare_32_vs_8_bit.png)

### 4. Mobile View (390 px Width)
![Mobile Chatbot View](docs/screenshots/04_phone_chatbot.png)

### 5. Static Animated Landing Page (GitHub Pages)
![Landing Page](docs/screenshots/05_landing_page.png)

---

## Review Docs & Reports
- [Final Review Document](docs/FINAL_REVIEW.md)
- [5-Minute Demo Script](docs/DEMO_SCRIPT.md)
- [Viva Q&A (25 Questions)](docs/VIVA_QA.md)
- [Review 1 Summary](docs/REVIEW1.md)
- [Technical Report](reports/report.md)
