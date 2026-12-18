import torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass

USER, ASSIST, END, PAD = 256, 257, 258, 259

@dataclass
class Config:
    vocab: int = 260
    dim: int = 384
    layers: int = 6
    heads: int = 6
    ctx: int = 512

def encode_chat(msgs, add_prompt=False):
    ids, lab = [], []
    for m in msgs:
        a = m["role"] == "assistant"
        b = list(m["content"].encode("utf-8"))
        ids += [ASSIST if a else USER] + b + [END]
        lab += ([-100] + b + [END]) if a else [-100] * (len(b) + 2)
    if add_prompt:
        ids.append(ASSIST); lab.append(-100)
    return ids, lab

class RMSNorm(nn.Module):
    def __init__(s, d, eps=1e-6):
        super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps
    def forward(s, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps) * s.w

def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)

class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.h = c.heads
        s.n1, s.n2 = RMSNorm(c.dim), RMSNorm(c.dim)
        s.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        s.o = nn.Linear(c.dim, c.dim, bias=False)
        hid = int(c.dim * 8 / 3 / 8) * 8
        s.g = nn.Linear(c.dim, hid, bias=False)
        s.u = nn.Linear(c.dim, hid, bias=False)
        s.d = nn.Linear(hid, c.dim, bias=False)
    def forward(s, x, cos, sin):
        B, T, C = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, C // s.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.o(y.transpose(1, 2).reshape(B, T, C))
        h = s.n2(x)
        return x + s.d(F.silu(s.g(h)) * s.u(h))

class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.emb = nn.Embedding(c.vocab, c.dim)
        s.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        s.norm = RMSNorm(c.dim)
        s.head = nn.Linear(c.dim, c.vocab, bias=False)
        s.apply(s._init)
        s.head.weight = s.emb.weight
        hd = c.dim // c.heads
        f = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        a = torch.outer(torch.arange(c.ctx).float(), f)
        s.register_buffer("cos", a.cos(), persistent=False)
        s.register_buffer("sin", a.sin(), persistent=False)
    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)
    def forward(s, idx, tgt=None):
        T = idx.size(1)
        x = s.emb(idx)
        for b in s.blocks:
            x = b(x, s.cos[:T], s.sin[:T])
        lg = s.head(s.norm(x))
        loss = None
        if tgt is not None:
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100)
        return lg, loss
    @torch.no_grad()
    def generate(s, ids, n=256, temp=0.7, top_k=40, top_p=0.9):
        dev = next(s.parameters()).device
        x = torch.tensor([ids], device=dev)
        out = []
        for _ in range(n):
            lg, _ = s(x[:, -s.c.ctx:])
            lg = lg[0, -1] / max(temp, 1e-4)
            lg[[USER, ASSIST, PAD]] = float("-inf")
            v = torch.topk(lg, top_k).values[-1]
            lg[lg < v] = float("-inf")
            sl, si = torch.sort(lg, descending=True)
            p = F.softmax(sl, -1)
            sl[(torch.cumsum(p, -1) - p) > top_p] = float("-inf")
            lg = torch.full_like(lg, float("-inf")).scatter(0, si, sl)
            nx = torch.multinomial(F.softmax(lg, -1), 1)
            if nx.item() == END:
                break
            out.append(nx.item())
            x = torch.cat([x, nx.view(1, 1)], 1)
        return bytes(out).decode("utf-8", "ignore")
