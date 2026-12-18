import json, os, sys, threading, urllib.request, torch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from model import GPT, Config, encode_chat
PORT = int(os.getenv("PORT", 8080))
TOKEN = os.getenv("TOKEN", "")
BASE = os.getenv("BASE_MODEL", "")
REPO = os.getenv("REPO", "mertcakh2-cmd/saul-ai")
CK = "out/model.pt"
lock = threading.Lock()

if BASE:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(BASE)
    lm = AutoModelForCausalLM.from_pretrained(BASE).eval()
    def brain(msgs, n, temp):
        text = tk.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = tk(text, return_tensors="pt")
        with torch.no_grad():
            o = lm.generate(**enc, max_new_tokens=n, do_sample=True, temperature=temp, top_p=0.9)
        return tk.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
else:
    if not os.path.exists(CK):
        os.makedirs("out", exist_ok=True)
        try:
            urllib.request.urlretrieve(f"https://github.com/{REPO}/releases/download/model-latest/model.pt", CK)
        except Exception as e:
            sys.exit(f"No model. Run the Train workflow, python train.py, or set BASE_MODEL. ({e})")
    ck = torch.load(CK, map_location="cpu")
    m = GPT(Config(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    def brain(msgs, n, temp):
        ids, _ = encode_chat(msgs, True)
        return m.generate(ids[-(m.c.ctx - n):], n, temp)

TOOLS = [{
    "name": "chat",
    "description": "Chat with the AI. Pass messages [{role, content}] or a single message string.",
    "inputSchema": {"type": "object", "properties": {
        "messages": {"type": "array", "items": {"type": "object"}},
        "message": {"type": "string"},
        "max_tokens": {"type": "integer"},
        "temperature": {"type": "number"}}},
}]

def call_chat(a):
    msgs = a.get("messages") or [{"role": "user", "content": a.get("message", "")}]
    with lock:
        return brain(msgs, int(a.get("max_tokens", 256)), float(a.get("temperature", 0.7)))

def rpc(r):
    meth, i, p = r.get("method"), r.get("id"), r.get("params") or {}
    if i is None:
        return None
    try:
        if meth == "initialize":
            res = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                   "serverInfo": {"name": "saul-ai", "version": "1.0"}}
        elif meth == "tools/list":
            res = {"tools": TOOLS}
        elif meth == "tools/call":
            if p.get("name") != "chat":
                raise ValueError("unknown tool")
            res = {"content": [{"type": "text", "text": call_chat(p.get("arguments") or {})}]}
        elif meth == "ping":
            res = {}
        else:
            return {"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "method not found"}}
        return {"jsonrpc": "2.0", "id": i, "result": res}
    except Exception as e:
        return {"jsonrpc": "2.0", "id": i, "error": {"code": -32000, "message": str(e)}}

class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def send(s, code, obj=None):
        s.send_response(code)
        s.send_header("Access-Control-Allow-Origin", "*")
        s.send_header("Access-Control-Allow-Headers", "*")
        s.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        if obj is None:
            s.send_header("Content-Length", "0"); s.end_headers(); return
        b = json.dumps(obj).encode()
        s.send_header("Content-Type", "application/json")
        s.send_header("Content-Length", str(len(b)))
        s.end_headers(); s.wfile.write(b)
    def authed(s):
        return not TOKEN or s.headers.get("Authorization") == "Bearer " + TOKEN
    def do_OPTIONS(s): s.send(204)
    def do_GET(s): s.send(200, {"ok": True, "name": "saul-ai"})
    def do_POST(s):
        if not s.authed():
            return s.send(401, {"error": "unauthorized"})
        body = json.loads(s.rfile.read(int(s.headers.get("Content-Length", 0))) or "{}")
        if s.path.startswith("/mcp"):
            r = rpc(body)
            return s.send(202) if r is None else s.send(200, r)
        if s.path.startswith("/chat"):
            return s.send(200, {"reply": call_chat(body)})
        s.send(404, {"error": "not found"})

print(f"Saul AI MCP server on http://0.0.0.0:{PORT}/mcp")
ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
