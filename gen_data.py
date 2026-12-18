import json, random, argparse, os
p = argparse.ArgumentParser()
p.add_argument("--hf", action="store_true")
p.add_argument("--n", type=int, default=20000)
p.add_argument("--ds", default="HuggingFaceH4/ultrachat_200k")
a = p.parse_args()
os.makedirs("data", exist_ok=True)
rows = []
def add(u, r):
    rows.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": r}]})
for u, r in [
    ("hi", "Hi! How can I help you today?"),
    ("hello", "Hello! What can I do for you?"),
    ("who are you?", "I'm Saul AI, a small language model trained with PyTorch."),
    ("what can you do?", "I can chat, answer questions and help with simple tasks."),
    ("thanks", "You're welcome!"),
]:
    for _ in range(40):
        add(u, r)
for _ in range(3000):
    x, y = random.randint(0, 999), random.randint(0, 999)
    add(f"What is {x} + {y}?", f"{x} + {y} = {x + y}")
    add(f"What is {x} - {y}?", f"{x} - {y} = {x - y}")
    x, y = random.randint(0, 99), random.randint(0, 99)
    add(f"What is {x} * {y}?", f"{x} * {y} = {x * y}")
if a.hf:
    from datasets import load_dataset
    ds = load_dataset(a.ds, split="train_sft", streaming=True)
    k = 0
    for ex in ds:
        m = ex["messages"][:2]
        if len(m) == 2 and len(m[0]["content"]) + len(m[1]["content"]) < 900:
            rows.append({"messages": m}); k += 1
        if k >= a.n:
            break
random.shuffle(rows)
with open("data/chat.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("wrote", len(rows), "examples")
