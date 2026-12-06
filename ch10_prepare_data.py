"""Chapter 10: prepare data to fine-tune a model to reply like Ama.

Fine-tuning tools expect examples as conversations. This script checks Ama's
examples, converts them, splits them into training and validation sets, and
counts the tokens, which is what you pay for.

Run:  python ch10_prepare_data.py
"""
import json
import os

from ama import DATA, count_tokens

SYSTEM = "You reply to customers of Ama's Gadgets, a phone accessories shop in Accra."

with open(os.path.join(DATA, "ama_style.jsonl"), encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

problems = [i for i, r in enumerate(rows, 1) if not r.get("customer", "").strip() or not r.get("ama", "").strip()]
if problems:
    raise SystemExit(f"Empty customer or reply on line(s) {problems}. Fix them first.")

conversations = [{"messages": [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": r["customer"]},
    {"role": "assistant", "content": r["ama"]},
]} for r in rows]

validation = conversations[::5]  # every fifth example checks the model during training
training = [c for i, c in enumerate(conversations) if i % 5 != 0]

for name, part in (("finetune_train.jsonl", training), ("finetune_validation.jsonl", validation)):
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in part)

tokens = sum(count_tokens(" ".join(m["content"] for m in c["messages"])) for c in training)
print(f"{len(rows)} examples: {len(training)} for training, {len(validation)} for validation")
print(f"Training set: about {tokens:,} tokens. Three passes (epochs) means about {tokens * 3:,} tokens of training.")
print("Written: data/finetune_train.jsonl and data/finetune_validation.jsonl")
print("\nOne training example:\n" + json.dumps(training[0], indent=2, ensure_ascii=False))
