"""Chapter 3: how a model gets training examples without anyone labelling them.

Self-supervised learning hides part of the text and uses the hidden part as the answer.
Auto-regressive models (GPT, Claude, Gemma) hide the NEXT word.
Masked models (BERT) hide words in the MIDDLE.

Run:  python ch03_self_supervised.py
"""
import random

text = "Never share your MoMo PIN with anyone, not even someone who says they work for the network."
words = text.split()

print("Auto-regressive examples (guess the next word):")
for i in range(3, 9):
    print(f"  {' '.join(words[:i]):<55} -> {words[i]}")

print("\nMasked examples (guess the hidden word):")
random.seed(7)
for _ in range(4):
    hidden = random.randrange(len(words))
    masked = " ".join("[MASK]" if j == hidden else w for j, w in enumerate(words))
    print(f"  {masked}\n    answer: {words[hidden]}")

print(f"\nOne sentence of {len(words)} words gave {len(words) - 1} next-word examples, with no human labelling.")
