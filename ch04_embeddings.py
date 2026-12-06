"""Chapter 4: turn text into numbers that capture meaning, then search by meaning.

Run:  python ch04_embeddings.py "your search here"
"""
import sys

from ama import EMBED_MODEL, cosine, embed, load_json

# 1. Words with similar meanings get similar numbers.
words = ["car", "vehicle", "banana", "money", "cash", "MoMo"]
vectors = dict(zip(words, embed(words)))
print(f"Embedding model: {EMBED_MODEL}. Each text becomes {len(vectors['car'])} numbers.")
print("First five numbers for 'car':", [round(x, 3) for x in vectors["car"][:5]], "\n")
for a, b in [("car", "vehicle"), ("car", "banana"), ("money", "cash"), ("MoMo", "money"), ("MoMo", "banana")]:
    print(f"  {a:>6} vs {b:<8} similarity {cosine(vectors[a], vectors[b]):.2f}")

# 2. Search Ama's inbox by meaning, not by matching words.
query = " ".join(sys.argv[1:]) or "My package has not arrived yet"
inbox = [m["text"] for m in load_json("inbox.json")]
query_vector, *inbox_vectors = embed([query] + inbox)
ranked = sorted(zip(inbox, inbox_vectors), key=lambda pair: cosine(query_vector, pair[1]), reverse=True)

print(f"\nMessages closest in meaning to: {query!r}")
for text, vector in ranked[:3]:
    print(f"  {cosine(query_vector, vector):.2f}  {text}")
