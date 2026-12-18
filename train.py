import json, math, os, time, argparse, torch
from model import GPT, Config, encode_chat
p = argparse.ArgumentParser()
p.add_argument("--data", default="data/chat.jsonl")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--dim", type=int, default=384)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--ctx", type=int, default=512)
p.add_argument("--out", default="out/model.pt")
p.add_argument("--resume", action="store_true")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ids, lab = [], []
for line in open(a.data):
    i, l = encode_chat(json.loads(line)["messages"])
    ids += i; lab += l
while len(ids) < a.ctx * 8:
    ids = ids + ids; lab = lab + lab
ids, lab = torch.tensor(ids), torch.tensor(lab)
n = min(int(len(ids) * 0.97), len(ids) - 2 * a.ctx - 2)
def batch(split):
    lo, hi = (0, n) if split == "train" else (n, len(ids))
    ix = torch.randint(lo, hi - a.ctx - 1, (a.bs,))
    x = torch.stack([ids[i:i + a.ctx] for i in ix])
    y = torch.stack([lab[i + 1:i + a.ctx + 1] for i in ix])
    return x.to(dev), y.to(dev)
cfg = Config(dim=a.dim, layers=a.layers, heads=a.heads, ctx=a.ctx)
model = GPT(cfg).to(dev)
if a.resume and os.path.exists(a.out):
    model.load_state_dict(torch.load(a.out, map_location=dev)["state"])
print("params: %.1fM  device: %s" % (sum(p.numel() for p in model.parameters()) / 1e6, dev))
dec = [p for p in model.parameters() if p.dim() >= 2]
nod = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
def lr_at(s):
    w = min(100, a.steps // 10 + 1)
    if s < w:
        return a.lr * (s + 1) / w
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, a.steps - w))))
def save():
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict()}, a.out)
t0 = time.time()
for s in range(a.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    x, y = batch("train")
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if s % 50 == 0:
        print(f"step {s} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    if s % 250 == 249:
        model.eval()
        with torch.no_grad():
            vl = sum(model(*batch("val"))[1].item() for _ in range(5)) / 5
        model.train()
        print(f"  val loss {vl:.3f}", flush=True)
        save()
save()
print("saved", a.out)
