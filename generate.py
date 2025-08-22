import torch
from model import GPT, Cfg  # import your GPT class and config
import os

cfg = Cfg()
device = cfg.device

# Load vocab
with open(cfg.data_path, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}

def encode(s):
    # map unknown characters to newline to avoid errors
    return torch.tensor([stoi.get(c, stoi.get('\n',0)) for c in s], dtype=torch.long)

def decode(t):
    return "".join(itos[int(i)] for i in t)

# Load Fine-Tuned Model
model = GPT(vocab_size, cfg.block_size, cfg.d_model, cfg.n_head, cfg.n_layer, cfg.dropout)
fine_tuned_path = "checkpoints/mini_gpt_finetuned.pt"

if not os.path.exists(fine_tuned_path):
    raise FileNotFoundError(f"Fine-tuned checkpoint not found at {fine_tuned_path}")

state_dict = torch.load(fine_tuned_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()
print(f"Loaded fine-tuned model with {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")

# generate text according to the prompt
def generate_text(prompt="\n", max_tokens=400, temperature=0.8, top_k=50):
    context = encode(prompt).unsqueeze(0).to(device)
    if context.shape[1] == 0:
        context = torch.tensor([[stoi.get('\n',0)]], device=device)
    model.eval()
    for _ in range(max_tokens):
        idx_cond = context[:, -cfg.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature  # temperature scaling

        # top-k sampling
        if top_k is not None:
            v, ix = torch.topk(logits, top_k)
            probs = torch.zeros_like(logits).scatter_(1, ix, torch.softmax(v, dim=-1))
        else:
            probs = torch.softmax(logits, dim=-1)

        next_id = torch.multinomial(probs, num_samples=1)
        context = torch.cat((context, next_id), dim=1)
    return decode(context[0].tolist())

# -------------------- Interactive Mode --------------------
if __name__ == "__main__":
    print("=== Mini GPT Fine-Tuned Text Generator ===")
    while True:
        prompt = input("\nEnter prompt (or 'quit' to exit): ")
        if prompt.lower() == "quit":
            break
        generated = generate_text(prompt, max_tokens=400, temperature=0.8, top_k=50)
        print("\n--- GENERATED ---\n")
        print(generated)
        print("\n-----------------\n")
