import os

import ollama

LLAMA_MODEL = "llama3.2:3b"
MODEL_OVERRIDE = os.environ.get("HELPDESK_MODEL")
MODEL = MODEL_OVERRIDE or "qwen3:8b"
JUDGE_MODEL = os.environ.get("HELPDESK_JUDGE_MODEL", MODEL_OVERRIDE or LLAMA_MODEL)


def local_client():
    return ollama.Client(host="http://127.0.0.1:11434", timeout=120, trust_env=False)


def model_request(model=MODEL):
    request = {"model": model}
    if model.rsplit("/", 1)[-1].startswith("qwen3"):
        request["think"] = False
    return request
