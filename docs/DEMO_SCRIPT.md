# CompressRoute — 5-Minute Final Review Demo Script

**Live URL:** `https://compressroute.streamlit.app/` (or run locally: `python -m streamlit run streamlit_app.py`)

---

### Step 1: Open the App (0:00 – 0:30)
- Show the clean landing screen: **CompressRoute** title, 3 tabs (**Chatbot**, **Find a model**, **32-bit vs 8-bit**), no cluttered sidebar.
- Point out the default tab is **Chatbot**, powered by real 8-bit ONNX models downloaded from Hugging Face (`Dhanuskarthi/compressroute-models`).

### Step 2: Ask 3 Banking Questions (0:30 – 1:30)
1. Click **"I lost my card and need to freeze it"** (or type: `"My card was stolen yesterday"`). Show the predicted intent, confidence %, and fast CPU latency (~15–20 ms).
2. Click **"My contactless payment is not working"**. Point out the `"Other possible meanings"` expander showing the top-3 scores.
3. Type **"hi"** to show small talk is handled instantly without calling the ONNX model.

### Step 3: Show an Unsure or Out-of-Scope Answer (1:30 – 2:15)
- Type an ambiguous or off-topic message (e.g., `"I lost my debit card and need to freeze it"` or `"what is the weather today"`).
- Explain honestly: *"When confidence is under 50%, the bot asks 'Did you mean:' with the top-3 choices; when under 20%, it says it only handles banking questions. Under each answer, 'Other possible meanings' keeps errors transparent."*

### Step 4: Flip "Compare 32-bit vs 8-bit" (2:15 – 3:00)
- Turn on the **Compare 32-bit vs 8-bit** toggle (`"Same question, same model family, different number size (32-bit vs 8-bit)"`).
- Ask **"I forgot my app passcode"**.
- Show the side-by-side **32-bit vs 8-bit on your last question** panel comparing intent, confidence, and latency.

### Step 5: Show "Find a model" with 2 Examples (3:00 – 3:45)
- Switch to the **Find a model** tab.
- Click **"Fast on a CPU"** -> shows `DistilBERT Baseline (ONNX INT8)` (**91.3%**, **19 ms**, **132 MB**) with a plain-English explanation comparing against ONNX 32-bit BERT.
- Click **"Small for a phone"** -> switches to `Distilled Student 4L (ONNX INT8)` (**89.9%**, **13 ms**, **119 MB**).

### Step 6: Show the "32-bit vs 8-bit" Chart & Table (3:45 – 4:15)
- Switch to the **32-bit vs 8-bit** tab.
- Point out the 6-row ONNX table with `(Best)` marked in Accuracy (`93.15%`), Size (`118.8 MB`), and Speed (`13.4 ms`).
- Toggle the grouped bar chart between **Size**, **Speed**, and **Accuracy**.

### Step 7: Show GitHub & Automated Tests (4:15 – 4:40)
- Show the GitHub repository (`Dhanuskarthi/Natural-Language-Processing`) and **Actions** tab (`ruff` lint + `pytest` including `AppTest` smoke test).

### Step 8: Close with Honest Limitations (4:40 – 5:00)
- Summarize: *"Benchmarked on one laptop CPU (`AMD Ryzen 3 7320U`), student trained 4 epochs vs teacher 6, and distillation gave no accuracy gain over CE-only—the real win is 8-bit quantization cutting size by half and speeding up CPU inference 2x–5x vs ONNX 32-bit."*
