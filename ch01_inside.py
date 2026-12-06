"""Chapter 1: look inside the model file, then ask it the same question three times.

Run:  python ch01_inside.py
"""
import json
import urllib.request

from ama import CHAT_MODEL, OLLAMA_URL, chat, post

show = post("/api/show", {"model": CHAT_MODEL, "verbose": True})
info = show["model_info"]
arch = info["general.architecture"]
settings = dict(line.split(None, 1) for line in show.get("parameters", "").splitlines() if line.strip())
with urllib.request.urlopen(OLLAMA_URL + "/api/tags") as response:
    size = next(m["size"] for m in json.load(response)["models"] if m["name"] == CHAT_MODEL)

params = info["general.parameter_count"]
vocab = len(info["tokenizer.ggml.tokens"])
width = info[f"{arch}.embedding_length"]  # how many numbers describe each token inside the model

print(f"Model: {CHAT_MODEL}")
print(f"Parameters: {params:,}")
print(f"File size: {size / 1e6:,.0f} MB, about {size * 8 / params:.1f} bits per parameter "
      f"(stored as {show['details']['quantization_level']})")
print(f"Layers: {info[f'{arch}.block_count']}. Inside the model, each token is a list of {width:,} numbers.")
print(f"The vocabulary table alone: {vocab:,} tokens x {width:,} numbers = {vocab * width:,} parameters "
      f"({vocab * width / params:.0%} of the model)")
print(f"Default temperature: {settings.get('temperature', 'not set')}")

question = "In one sentence, what is Mobile Money (MoMo) in Ghana?"
print(f"\nThe same question three times: {question!r}")
for run in range(1, 4):
    print(f"  {run}. {chat(question)['message']['content'].strip()}")
