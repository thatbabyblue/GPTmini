# MiniGPT – Character-Level Transformer
<p align="center">
  <img src="assets/logo.png" alt="MiniGPT Logo" width="300"/>
</p>

<h1 align="center">MiniGPT</h1>
<p align="center">
  <em>A tiny GPT-style Transformer trained on Shakespeare, fine-tuned on modern English.</em>
</p>

This project implements a **mini GPT-style Transformer** trained on Shakespeare text and fine-tuned on modern English.  
It is built from scratch with **PyTorch**, following the GPT training and text generation process.

---

## 🚀 Features
- Character-level Transformer (no external tokenizers).
- Pretrained on Shakespeare dataset.
- Fine-tuning support on new text datasets.
- Text generation with **temperature**, **top-k sampling**, and configurable max tokens.

---

## 📂 Project Structure
```
.
├── assets 
│   └── logo.png
├── fine_tune.py
├── generate.py
├── input.txt
├── model.py
├── modern_text.txt
├── README.md
└── train.py
```

📖 **Usage**
------------

### 1. Pretraining (Shakespeare)

Make sure `input.txt` is in the root directory. Run:

```bash
python train.py
```
### 2. Fine-Tuning(modern English)

Place your dataset in modern_text.txt, then run:

```bash
python fine_tune.py
```
### 3. Text Generation

After fine-tuning, you can generate text, simply run:

```bash
python generate.py
```

🔧 **Configuration**
--------------------

All hyperparameters (like block_size, n_layer, n_head, d_model, dropout, etc.) are defined in model.py under the Cfg class.

During generation you can adjust:

- **temperature** → randomness in sampling
- **top-k** → restrict to most likely tokens
- **max_new_tokens** → how many tokens to generate

🙌 **Acknowledgements**

- Inspired by [**Andrej Karpathy’s nanoGPT**](https://github.com/karpathy/nanoGPT)
- Built with PyTorch







