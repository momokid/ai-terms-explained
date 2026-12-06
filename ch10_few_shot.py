"""Chapter 10: before fine-tuning, try showing the model a few examples in the prompt.

This is called few-shot prompting. It costs nothing to try and often gets you
most of the way.

Run:  python ch10_few_shot.py
"""
import json
import os

from ama import CHAT_MODEL, DATA, chat

with open(os.path.join(DATA, "ama_style.jsonl"), encoding="utf-8") as f:
    examples = [json.loads(line) for line in f if line.strip()][:4]

shots = "\n\n".join(f"Customer: {e['customer']}\nAma: {e['ama']}" for e in examples)
NEW_MESSAGES = [
    "Do you have screen protectors for Samsung A15?",
    "My power bank is not charging. I bought it 10 days ago.",
]

print(f"Model: {CHAT_MODEL}\n")
for message in NEW_MESSAGES:
    plain = chat(f"Reply to this customer of a phone accessories shop in Accra.\n\nCustomer: {message}")
    few_shot = chat(f"Reply exactly in Ama's style, as in these examples.\n\n{shots}\n\n"
                    f"Customer: {message}\nAma:")
    print(f"CUSTOMER: {message}")
    print(f"PLAIN PROMPT:\n{plain['message']['content'].strip()}\n")
    print(f"WITH 4 EXAMPLES:\n{few_shot['message']['content'].strip()}\n")
