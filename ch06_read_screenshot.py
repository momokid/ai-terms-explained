"""Chapter 6: a multimodal model reads a payment screenshot.

A customer sends Ama a screenshot that says "Payment Successful".
The vision model can read it. Can it tell whether the money really arrived?

Run:  python ch06_read_screenshot.py [path/to/image.png]
"""
import base64
import os
import sys

from ama import DATA, VISION_MODEL, post

image_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "payment-screenshot.png")
with open(image_path, "rb") as f:
    image = base64.b64encode(f.read()).decode()

QUESTIONS = [
    "Describe this image in one or two sentences.",
    "What is the amount, the transaction ID and the sender's name?",
    "Is this payment real?",
]

print(f"Model: {VISION_MODEL}\n")
for question in QUESTIONS:
    reply = post("/api/generate", {
        "model": VISION_MODEL, "prompt": question, "images": [image],
        "stream": False, "options": {"temperature": 0},
    })
    print(f"Q: {question}\nA: {reply['response'].strip()}  ({reply['total_duration'] / 1e9:.1f}s)\n")
