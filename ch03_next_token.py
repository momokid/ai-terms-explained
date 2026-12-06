"""Chapter 3: watch an auto-regressive model write, one token at a time.

At each step we ask the model for ONE token, show its top guesses with their
probabilities, add the winner to the text, and ask again.

Run:  python ch03_next_token.py
"""
import math

from ama import CHAT_MODEL, post

text = "Dear customer, please never share your MoMo PIN with"

print(f"Model: {CHAT_MODEL}\nStart: {text!r}\n")
for step in range(1, 9):
    reply = post("/api/generate", {
        "model": CHAT_MODEL, "prompt": text, "raw": True, "stream": False,
        "logprobs": True, "top_logprobs": 5,
        "options": {"num_predict": 1, "temperature": 0},  # temperature 0: always take the top guess
    })
    guesses = reply["logprobs"][0]["top_logprobs"]
    shown = ", ".join(f"{g['token']!r} {math.exp(g['logprob']):.0%}" for g in guesses)
    print(f"Step {step}: {shown}")
    text += reply["response"]

print(f"\nResult: {text!r}")
