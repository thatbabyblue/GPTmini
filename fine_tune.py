#fine-tuned version based on the trained model

import os
import torch
import torch.nn.functional as F
from model import GPT, Cfg
from train import encode, decode

cfg = Cfg()
device = cfg.device

# Paths
checkpoint_path = "checkpoints/mini_gpt.pt"       # Shakespeare-trained model
modern_text_path = "modern_text.txt"             # modern English dataset
fine_tuned_path = "checkpoints/mini_gpt_finetuned.pt"

# Load modern text
with open(modern_text_path, "r", encoding="utf-8") as f:
    modern_text = f.read()

# Make sure vocab matches training vocab
with open(cfg.data_path, "r", encoding="utf-8") as f:
    shakespeare_text = f.read()
chars = sorted(list(set(shakespeare_text)))
vocab_size = len(chars)
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}

def encode_safe(s):
    # replace unknown characters with newline
    return torch.tensor([stoi.get(c, stoi.get("\n",0)) for c in s], dtype=torch.long)

data = encode_safe(modern_text)
n = len(data)

def get_batch(batch_size=cfg.batch_size, block_size=cfg.block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# Load the pretrained model(on shakespeare dataset) for fine-tuning
model = GPT(vocab_size, cfg.block_size, cfg.d_model, cfg.n_head, cfg.n_layer, cfg.dropout)
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
state_dict = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.train()
print(f"Loaded model with {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)  # small LR for gentle fine-tuning

# fine-tuning training
max_iters = 5000   # adjust as needed
eval_interval = 200

@torch.no_grad()
def estimate_loss():
    model.eval()
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    model.train()
    return loss.item()

for it in range(1, max_iters+1):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if it % eval_interval == 0 or it == 1:
        val_loss = estimate_loss()
        print(f"Iter {it:5d} | Fine-tune loss {val_loss:.4f}")

# save fine-tuned model
os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), fine_tuned_path)
print(f"Fine-tuned model saved to {fine_tuned_path}")

# Test generation
model.eval()
prompt = "\nHello, my name is Oceanor"
context = encode_safe(prompt).unsqueeze(0).to(device)
with torch.no_grad():
    out = model.generate(context, max_new_tokens=400)[0].tolist()
print("\n--- SAMPLE GENERATED ---\n")
print(decode(out))
print("\n------------------------\n")
