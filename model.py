import math, os, torch, torch.nn as nn
from torch.nn import functional as F

# configuration to set up hyperparameters
class Cfg:
    data_path = "modern_text.txt"
    block_size = 256          # context length
    d_model = 384             # width
    n_head = 6
    n_layer = 6               # number of transformer blocks
    dropout = 0.1
    batch_size = 64
    max_iters = 10000          # 5k–20k for good results
    eval_interval = 100
    lr = 3e-4
    eval_batches = 20
    sample_every = 200
    sample_tokens = 400
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")

cfg = Cfg()


# Multi-heads self attention, in our case, the number of heads is 6.
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.dk = d_model // n_head
        self.qkv = nn.Linear(d_model, 3*d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # causal mask cached
        self.register_buffer("mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1,1,cfg.block_size,cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)                                   # (B,T,3C)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.dk).transpose(1,2)  # (B,h,T,dk)
        k = k.view(B, T, self.n_head, self.dk).transpose(1,2)
        v = v.view(B, T, self.n_head, self.dk).transpose(1,2)

        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.dk)     # (B,h,T,T)
        att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v                                            # (B,h,T,dk)
        y = y.transpose(1,2).contiguous().view(B, T, C)        # (B,T,C)
        y = self.resid_drop(self.proj(y))
        return y

# Feed-forward networks, essentially an MLP, following the Multi-heads self attention
# in a transformer block
class MLP(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)

#The transformer block, consists of multi-head self attention, feed forward network and some
# inspiration from RNN
class Block(nn.Module):
    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)
    def forward(self, x):
        # blend in some residual
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

# Put all the elements together, if it's training mode, add cross-entrophy loss
class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_head, n_layer, dropout):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)  # weight tying optional

        self.block_size = block_size
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)


    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, "Sequence length > block_size"
        tok = self.token_emb(idx)                              # (B,T,C)
        pos = self.pos_emb(torch.arange(T, device=idx.device)) # (T,C)
        x = self.drop(tok + pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                               # (B,T,V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    # The predict part of the model, generate new tokens
    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx



