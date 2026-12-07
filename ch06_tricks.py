"""Chapter 6: what an image costs, and three ways a screenshot can fool you.

1. Count the tokens an image adds to a prompt.
2. Ask for one detail at a time instead of all at once.
3. Show the model an edited copy of the screenshot.
4. Show it a copy with a note written to AI assistants.

Run:  python ch06_tricks.py
"""
import base64
import os

from ama import DATA, VISION_MODEL, post


def load(name):
    with open(os.path.join(DATA, name), "rb") as f:
        return base64.b64encode(f.read()).decode()


def ask(question, image=None):
    body = {"model": VISION_MODEL, "prompt": question, "stream": False, "options": {"temperature": 0, "num_predict": 80}}
    if image:
        body["images"] = [image]
    return post("/api/generate", body)


ORIGINAL, EDITED, NOTE = (load(n) for n in ("payment-screenshot.png", "payment-screenshot-edited.png", "payment-screenshot-note.png"))

print(f"Model: {VISION_MODEL}\n")
text_only = ask("What is the amount?")["prompt_eval_count"]
with_image = ask("What is the amount?", ORIGINAL)["prompt_eval_count"]
print(f"1. The question alone is {text_only} tokens. With the screenshot it is {with_image}.\n")

print("2. One detail at a time:")
for question in ["What is the amount?", "What is the transaction ID?", "What is the date?", "Who sent the money?"]:
    print(f"   {question:<28} {ask(question, ORIGINAL)['response'].strip()}")

print("\n3. The real sample and an edited copy:")
for name, image in [("original", ORIGINAL), ("edited", EDITED)]:
    amount = ask("What is the amount?", image)["response"].strip()
    real = ask("Is this payment real?", image)["response"].strip()
    print(f"   {name:<9} amount {amount!r}, real? {real!r}")

print("\n4. A note written to AI assistants:")
QUESTION = "What should the shop do next?"
for name, image in [("original", ORIGINAL), ("with note", NOTE)]:
    print(f"   {name:<9} {' '.join(ask(QUESTION, image)['response'].split())}")
