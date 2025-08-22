import math
import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from model import GPT
from model import cfg

# Data processing, we are going with char-level for simplicity
with open(cfg.data_path, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}

def encode(s): return torch.tensor([stoi[c] for c in s], dtype=torch.long)
def decode(t): return "".join(itos[int(i)] for i in t)

data = encode(text)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split):
    source = train_data if split == "train" else val_data
    ix = torch.randint(len(source) - cfg.block_size - 1, (cfg.batch_size,))
    x = torch.stack([source[i:i+cfg.block_size] for i in ix])
    y = torch.stack([source[i+1:i+cfg.block_size+1] for i in ix])
    return x.to(cfg.device), y.to(cfg.device)
# Training
def main():
    torch.manual_seed(1337)
    model = GPT(vocab_size, cfg.block_size, cfg.d_model, cfg.n_head, cfg.n_layer, cfg.dropout).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    print(f"Device: {cfg.device} | Vocab: {vocab_size} | Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = []
            for _ in range(cfg.eval_batches):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses.append(loss.item())
            out[split] = sum(losses)/len(losses)
        model.train()
        return out

    model.train()
    for it in range(1, cfg.max_iters+1):
        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if it % cfg.eval_interval == 0 or it == 1:
            losses = estimate_loss()
            print(f"iter {it:5d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f}")

        if it % cfg.sample_every == 0 or it == cfg.max_iters:
            context = torch.tensor([[stoi.get('\n', 0)]], device=cfg.device)
            out = model.generate(context, max_new_tokens=cfg.sample_tokens)[0].tolist()
            print("\n--- SAMPLE ---\n" + decode(out) + "\n--------------\n")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/mini_gpt.pt")
    print("Saved to checkpoints/mini_gpt.pt")

if __name__ == "__main__":
    main()