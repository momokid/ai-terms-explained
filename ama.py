"""Small helpers for talking to Ollama on your own laptop. Python standard library only."""
import json
import math
import os
import sys
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("AMA_OLLAMA_URL", "http://localhost:11434")
# One setting per job. On a stronger laptop try: set AMA_CHAT_MODEL=gemma3:4b
CHAT_MODEL = os.environ.get("AMA_CHAT_MODEL", "gemma3:1b")
VISION_MODEL = os.environ.get("AMA_VISION_MODEL", "moondream")
EMBED_MODEL = os.environ.get("AMA_EMBED_MODEL", "all-minilm")

# Windows consoles default to an old code page that can't print ▁, emoji or other languages.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def post(path, body):
    """POST JSON to Ollama's local API and return the JSON reply."""
    request = urllib.request.Request(
        OLLAMA_URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Ollama said {e.code}: {e.read().decode(errors='replace')}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Can't reach Ollama at {OLLAMA_URL}. Is it running? ({e})")


def chat(prompt, model=CHAT_MODEL, **extra):
    """Send one message and return Ollama's full reply (text plus timings and token counts)."""
    return post("/api/chat", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        **extra,
    })


def count_tokens(text, model=CHAT_MODEL):
    """Ask Ollama how many tokens the model sees in this text."""
    reply = post("/api/generate", {
        "model": model, "prompt": text, "raw": True, "stream": False,
        "options": {"num_predict": 1},
    })
    return reply["prompt_eval_count"] - 1  # minus the hidden start-of-text token


def embed(texts):
    """Turn a list of texts into embeddings (lists of numbers)."""
    return post("/api/embed", {"model": EMBED_MODEL, "input": texts})["embeddings"]


def cosine(a, b):
    """How similar two embeddings are: 1 means same direction, 0 means unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def load_json(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)
