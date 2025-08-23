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
├── model.py # GPT model, config, encode/decode helpers
├── train.py # (if you used one for initial training)
├── finetune.py # script for fine-tuning on modern text
├── input.txt # training dataset (original Shakespeare text)
├── modern_text.txt # new dataset for fine-tuning
└── README.md # project documentation
```
