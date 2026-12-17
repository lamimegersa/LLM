# Tiny GPT from Scratch (PyTorch + TinyStories)

A beginner-friendly, end-to-end implementation of a **10.78M-parameter GPT language model** trained from scratch in PyTorch on a free **Tesla T4 GPU** using a **75 MB** subset of [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories).

Open the full 7-stage notebook: [`tiny_gpt_tinystories.ipynb`](tiny_gpt_tinystories.ipynb)

---

## Project Architecture

1. **Setup**: Verify CUDA GPU, install `datasets`, stream and save 75 MB (`87,047` stories) of `TinyStories`.
2. **Tokenization**: Build a character-level tokenizer (`vocab_size = 111`), split 90/10 at the story level (`70.7M` train / `7.8M` val tokens), save `uint16` `.bin` files, and inspect a 5-step BPE merge demo.
3. **Data Batching**: Memory-map `.bin` splits and sample `(64, 256)` `(x, y)` shifted batches (`16,384` tokens/step).
4. **Model (`TinyGPT`)**: 6 Transformer blocks, 6 attention heads, 384 embedding dimensions, Pre-LN LayerNorm, causal self-attention, GELU MLP, residual connections, and tied embeddings (**10,781,568** parameters).
5. **Training Loop**: Cross-entropy loss, `AdamW`, linear warmup + cosine LR decay (`6e-4` → `6e-5`), FP16 `autocast` + gradient clipping, validation evaluation, and auto-resuming checkpoints (Google Drive on Colab / `/kaggle/working/checkpoints` on Kaggle).
6. **Text Generation**: Autoregressive sampling with `temperature` and `top_k`, comparing outputs across training steps (`500`, `1500`, `3000`).
7. **Review**: Context-window efficiency (`5.1` char-tokens/word vs `~1.3` with BPE), scaling levers, and honest limits of a 10M-parameter model.

---

## Observed Training Run (Kaggle Tesla T4 GPU)

| Step | Train Loss | Val Loss | Notes |
| :---: | :---: | :---: | :--- |
| 0 | 4.7545 | 4.7552 | Random baseline ($\ln(111) \approx 4.71$) |
| 500 | 1.1839 | 1.1830 | Basic word shapes, frequent typos |
| 1500 | 0.7969 | 0.7962 | Real words and dialogue quotes |
| **3000** | **0.6953** | **0.7027** | Coherent short children's stories (~8.3 min total) |

---

## How to Run (Free GPU)

- **Google Colab**: Upload `tiny_gpt_tinystories.ipynb` → **Runtime → Change runtime type → T4 GPU** → **Run all** *(checkpoints auto-save to Google Drive)*.
- **Kaggle**: Import `tiny_gpt_tinystories.ipynb` → enable **GPU T4 x2** and **Internet** in the right sidebar → **Run All**.
