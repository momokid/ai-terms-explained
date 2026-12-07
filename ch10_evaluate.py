"""Chapter 10: score four ways of getting Ama's style, before paying for fine-tuning.

The test messages are the validation examples from ch10_prepare_data.py, which no
prompt below ever shows the model. Each reply is checked for four things Ama always
does. Run ch10_prepare_data.py first.

Run:  python ch10_evaluate.py
"""
import json
import os

from ama import CHAT_MODEL, DATA, chat

SIGN_OFF = "Ama, Ama's Gadgets"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return [json.loads(line)["messages"] for line in f if line.strip()]


train, tests = load("finetune_train.jsonl"), load("finetune_validation.jsonl")


def shots(n):
    return "\n\n".join(f"Customer: {m[1]['content']}\nAma: {m[2]['content']}" for m in train[:n])


RULES = ("You are Ama, owner of Ama's Gadgets, a phone accessories shop in Accra. Reply to the customer "
         "directly in one short paragraph of under 35 words. Call them dear. Be warm and practical. "
         f"No lists, no options, no placeholders. End with: {SIGN_OFF}")
APPROACHES = {
    "plain prompt": lambda msg: f"Reply to this customer of a phone accessories shop in Accra.\n\nCustomer: {msg}",
    "style rules": lambda msg: f"{RULES}\n\nCustomer: {msg}",
    "4 examples": lambda msg: f"Reply exactly in Ama's style, as in these examples.\n\n{shots(4)}\n\nCustomer: {msg}\nAma:",
    "8 examples": lambda msg: f"Reply exactly in Ama's style, as in these examples.\n\n{shots(8)}\n\nCustomer: {msg}\nAma:",
}
CHECKS = {
    "says dear": lambda r: "dear" in r.lower(),
    "signs off": lambda r: r.replace("’", "'").rstrip(" .!").endswith(SIGN_OFF),  # accept a curly apostrophe too
    "short": lambda r: len(r.split()) <= 35,
    "one reply": lambda r: not any(s in r for s in ("Option", "[", "**")),
}

print(f"Model: {CHAT_MODEL}. {len(tests)} test messages, {len(CHECKS)} checks each.\n")
samples = {}
for name, prompt in APPROACHES.items():
    passed = 0
    for test in tests:
        reply = chat(prompt(test[1]["content"]), options={"temperature": 0, "num_predict": 150})["message"]["content"].strip()
        passed += sum(check(reply) for check in CHECKS.values())
        samples.setdefault(test[1]["content"], {})[name] = reply
    print(f"{name:<13} passed {passed:>2} of {len(tests) * len(CHECKS)} checks")

question = tests[2][1]["content"]
print(f"\nCustomer: {question}\nAma really wrote: {tests[2][2]['content']}")
for name, reply in samples[question].items():
    print(f"\n{name}:\n{' '.join(reply.split())[:400]}")
