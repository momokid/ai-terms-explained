"""Chapter 3: what temperature does.

Part 1 takes the model's top five guesses for one next token and shows how temperature
reshapes their chances. Part 2 writes the same message at three temperatures, three times
each, and then once more with a fixed seed.

Run:  python ch03_temperature.py
"""
import math

from ama import CHAT_MODEL, chat, post

START = "Dear customer, please never share your MoMo PIN with"
reply = post("/api/generate", {
    "model": CHAT_MODEL, "prompt": START, "raw": True, "stream": False,
    "logprobs": True, "top_logprobs": 5, "options": {"num_predict": 1},
})
guesses = reply["logprobs"][0]["top_logprobs"]

print(f"Model: {CHAT_MODEL}\nThe top five guesses after {START!r}, shared out among those five:\n")
for t in [0.2, 0.5, 1.0, 1.5]:
    # Temperature divides the model's scores before they become chances:
    # below 1 the favourite pulls further ahead, above 1 the chances even out.
    weights = [math.exp(g["logprob"] / t) for g in guesses]
    shown = ", ".join(f"{g['token']!r} {w / sum(weights):.0%}" for g, w in zip(guesses, weights))
    print(f"  temperature {t}: {shown}")

PROMPT = "Write one short sentence thanking a customer for buying earbuds from Ama's Gadgets."
print(f"\n{PROMPT}")
for t in [0, 0.8, 1.5]:
    print(f"\nTemperature {t}:")
    for _ in range(3):
        text = chat(PROMPT, options={"temperature": t, "num_predict": 60})["message"]["content"]
        print("  " + " ".join(text.split()))

print("\nTemperature 0.8 with seed 42, twice:")
for _ in range(2):
    text = chat(PROMPT, options={"temperature": 0.8, "seed": 42, "num_predict": 60})["message"]["content"]
    print("  " + " ".join(text.split()))
