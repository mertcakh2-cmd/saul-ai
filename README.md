# Saul AI
PyTorch chat model + MCP server + Android app.

Train:  python gen_data.py --hf --n 20000 && python train.py --steps 4000
Or run the "Train model" workflow (weights go to release model-latest).
Serve:  python serve.py                       (own model, auto-downloads weights)
        BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct python serve.py   (pretrained brain)
Env:    PORT, TOKEN (optional bearer auth), REPO
MCP endpoint: POST /mcp, tool "chat". The APK is built by Actions into release apk-latest.
