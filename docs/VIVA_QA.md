# CompressRoute — 25 Viva Questions & Answers

1. **What is BERT?**  
   BERT (`bert-base-uncased`) is a pretrained Transformer language model with 12 encoder layers (~109.5M parameters) that reads text in both directions to understand context.

2. **How many layers do your three models have?**  
   BERT-base Teacher has **12 layers**, DistilBERT Baseline has **6 layers**, and our Student has **4 layers** (initialized from teacher layers `[0, 3, 6, 9]`).

3. **What dataset did you use?**  
   **Banking77** (`PolyAI/banking77`): 77 customer banking intents split into **9,002 train**, **1,001 validation**, and **3,080 test** queries (40 per class).

4. **What does 32-bit (FP32) vs 8-bit (INT8) mean?**  
   32-bit stores each model weight as a 4-byte decimal number; 8-bit rounds weights into 1-byte whole numbers, cutting size and speeding up CPU math.

5. **What is dynamic quantization?**  
   Dynamic quantization converts model weights to 8-bit ahead of time and quantizes activations on the fly during inference, requiring no extra training.

6. **Why does accuracy drop slightly after 8-bit quantization?**  
   Rounding 32-bit numbers into 256 integer levels introduces small rounding noise—in our runs, less than **0.65%** (`93.15%` to `92.70%` for Teacher; `90.10%` to `89.90%` for Student).

7. **What is Knowledge Distillation?**  
   Training a smaller student model to match both the true labels (Cross-Entropy) and the softened probability outputs of a larger teacher model (KL-divergence with temperature $T$).

8. **Did distillation actually improve your 4-layer student?**  
   No clear gain: with a 4-epoch student initialized from teacher layers `[0, 3, 6, 9]`, distillation scored **90.10%** vs **90.23%** without distillation. The benefit came from the smaller 4-layer size and 8-bit quantization.

9. **Why did DistilBERT INT8 (91.33%) beat Student INT8 (89.90%)?**  
   DistilBERT has 6 layers trained for 6 epochs, whereas our Student has 4 layers trained for 4 epochs (`132.36 MB` vs `118.77 MB` at ~21 ms $p_{95}$).

10. **What is ONNX and why did you use it?**  
    ONNX (Open Neural Network Exchange) is an open format for running models fast on CPUs via ONNX Runtime without needing PyTorch installed in production.

11. **How did you verify ONNX export didn't break the model?**  
    We compared PyTorch vs ONNX FP32 logits on test inputs and confirmed max output difference was under `1e-4` (e.g., `4.29e-06` for Teacher).

12. **What is your speedup, and which baseline do you compare against?**  
    Student 8-bit (`13.41 ms` $p_{50}$) is **9.75x faster** than PyTorch 32-bit BERT (`130.73 ms`) and **5.00x faster** than ONNX 32-bit BERT (`67.00 ms`).

13. **Why did your first full run only get 77.7% accuracy?**  
    3 epochs at `lr=2e-5` (843 steps) was too short for 77 fine-grained intents. Retraining for **6 epochs** at `lr=3.5e-5` reached **93.15%**.

14. **What is Pareto optimality in your model chooser?**  
    A model is Pareto-optimal if no other model is simultaneously more accurate, faster, and smaller.

15. **How does the "Find a model" chooser work?**  
    It detects the NLP task (TF-IDF + Logistic Regression), parses hardware/latency/size limits via regex, filters out models that fail limits, and ranks valid ones by goal weights (`Balanced`, `Fastest`, `Most accurate`, `Smallest`).

16. **What happens if no model fits the user's limits?**  
    Instead of crashing or returning an empty screen, it shows the **closest model** and tells the user which limit (ms or MB) to relax.

17. **Why do you NOT store `.onnx` files on GitHub?**  
    They are 119–418 MB each, which exceeds GitHub's 100 MB file limit. Instead, we host the 8-bit ONNX files on Hugging Face (`Dhanuskarthi/compressroute-models`) and verify SHA-256 checksums.

18. **Why is PyTorch not in `requirements.txt`?**  
    Removing PyTorch keeps Streamlit Cloud builds small (~150 MB) and avoids free-tier memory crashes. Live inference uses only `onnxruntime` and `tokenizer.json`.

19. **What happens if the Hugging Face download fails?**  
    The app never fakes a prediction; it falls back to keyword matching labelled `"Demo mode (no model loaded)"`.

20. **How do you handle out-of-scope or uncertain chatbot messages?**  
    Small talk (`hi`, `thanks`) is answered without calling the model; `< 20%` confidence says `"I can only help with banking questions"`; `< 50%` shows top-3 `"Did you mean:"` buttons.

21. **How did you evaluate the model chooser?**  
    We tested 40 scenarios in `tests/evaluate_selector.py` (**75.0% Top-1**, **100.0% Top-3**), noting honestly that expected labels were written after seeing the registry results.

22. **What are your main project limitations?**  
    Single laptop CPU (`AMD Ryzen 3 7320U`), single-run latency jitter, unequal epochs (4 vs 6), non-independent selector labels, and chatbot mistakes on tricky phrasing.

23. **How do you test the Streamlit app automatically?**  
    Using Streamlit's `AppTest` in `tests/test_app_smoke.py` inside GitHub Actions CI alongside `ruff` lint checks.

24. **Why did you use `p50` and `p95` latency?**  
    `p50` shows typical time per question (`13.41 ms`), while `p95` shows worst-case tail speed (`21.57 ms`) used to enforce strict SLA limits.

25. **What would you improve next with more GPU time?**  
    Retrain the 4-layer student for a fair 6 epochs, repeat the CPU benchmark 3 times for mean/std, and test an 8-layer student (`[0, 2, 3, 5, 6, 8, 9, 11]`).
