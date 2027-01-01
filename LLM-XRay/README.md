# LLM X-Ray — Interactive Visualization of LLM Inference

Local web application powered by **Qwen/Qwen2.5-1.5B-Instruct** ([Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) that generates real answers on your laptop and visualizes every internal stage of Transformer inference:

`Input → Tokenization → Token IDs → Embeddings → Transformer Layers → Attention → Hidden States → Logits → Probabilities → Next Token → Response`

## Project Structure

```text
LLM-XRay/
├── app.py              # Streamlit web interface (all tabs & controls)
├── model.py            # Local Qwen2.5-1.5B-Instruct loader, X-Ray pass & KV-cached generator
├── tokenizer.py        # AutoTokenizer wrapper & readable token formatting
├── visualization.py    # Plotly heatmaps, PCA plots, logits bars & HTML flow diagrams
├── requirements.txt    # Python dependencies
└── README.md           # Setup and usage guide
```

## How to Run Locally

1. **Install dependencies:**
   ```bash
   cd LLM-XRay
   python -m pip install -r requirements.txt
   ```

2. **Launch the Streamlit app:**
   ```bash
   python -m streamlit run app.py
   ```

3. **First launch:** The model `Qwen/Qwen2.5-1.5B-Instruct` (~3.1 GB) will download once from Hugging Face and cache locally in your user directory (`~/.cache/huggingface/hub/`). All subsequent runs load offline from cache.

## Features Included (Matches PRD)

- **Chat Tab:** Real local response from Qwen2.5-1.5B-Instruct with latency, token count, speed, and backend workflow summary.
- **Tokens Tab:** `Input → Tokenizer → Tokens → Token IDs` visual chips, token table, and chat-template inspection.
- **Embeddings Tab:** `Token → Token ID → Embedding Vector` stats (min/max/mean/std/L2 norm), raw slice viewer, heatmap, and 2D PCA projection.
- **Attention Tab:** Real causal attention heatmaps (`attn_implementation="eager"`) with **Layer (1–28)** and **Head (1–12 / Average)** controls.
- **Layers Tab:** Vertical Transformer architecture diagram (`Embeddings → Layer 1..28 → LM Head → Output`), Layer `1 / 10 / 20 / 28` quick presets, hidden-state 2D PCA, and L2 norm progression across all layers.
- **Logits Tab:** `Hidden State → LM Head → Logits → Softmax → Probabilities` top-15 bar chart & table with live Temperature updates.
- **Generation Tab:** Token-by-token autoregressive build-up, interactive step scrubber, and Top-5 competing candidate probabilities per step.
- **Sidebar Controls:** Temperature, Top-K, Top-P, Maximum new tokens, Transformer layer, Attention head, and raw vs. chat-template inspection toggle.
