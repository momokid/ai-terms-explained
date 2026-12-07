"""Chapter 4: where embeddings help, and where they fail.

Run:  python ch04_limits.py
"""
from ama import EMBED_MODEL, cosine, embed, load_json

inbox = [m["text"] for m in load_json("inbox.json")]

# 1. Keyword search: count the words a message shares with the query.
query = "My package has not arrived yet"
words = lambda text: set(text.lower().replace("?", "").replace(".", "").replace(",", "").split())
ranked = sorted(inbox, key=lambda text: len(words(query) & words(text)), reverse=True)
print(f"Keyword search for {query!r}:")
for text in ranked[:3]:
    print(f"  {len(words(query) & words(text))} shared words  {text}")

# 2. Pairs that mean the opposite, or the same thing in another language.
PARCEL = "Where is my parcel? It was supposed to come on Tuesday."
pairs = [
    ("I received my order", "I did not receive my order"),
    ("This message is a scam", "This message is not a scam"),
    ("The charger works perfectly", "The charger does not work"),
    (PARCEL, "Où est mon colis ? Il devait arriver mardi."),  # the same question in French
    (PARCEL, "¿Dónde está mi paquete? Debía llegar el martes."),  # and in Spanish
    (PARCEL, "Do you sell earbuds that work with Tecno phones?"),  # something unrelated, to compare
]
print(f"\nSimilarity with {EMBED_MODEL}:")
for a, b in pairs:
    va, vb = embed([a, b])
    print(f"  {cosine(va, vb):.2f}  {a}\n        {b}")
