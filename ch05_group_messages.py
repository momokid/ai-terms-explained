"""Chapter 5: unsupervised learning. Group messages with no labels at all.

K-means: pick K starting points, put every message with its nearest point,
move each point to the middle of its group, and repeat until nothing changes.
The groups have no names. A human looks at them and decides what they mean.

Run:  python ch05_group_messages.py
"""
from ama import cosine, embed, load_json

K = 4
texts = [m["text"] for m in load_json("inbox.json")]  # labels are ignored here
vectors = embed(texts)


def average(vecs):
    return [sum(column) / len(vecs) for column in zip(*vecs)]


# Start from K messages spread through the list, so every run gives the same result.
centres = [vectors[i * len(vectors) // K] for i in range(K)]
for _ in range(20):
    groups = [[] for _ in range(K)]
    for i, v in enumerate(vectors):
        nearest = max(range(K), key=lambda k: cosine(v, centres[k]))
        groups[nearest].append(i)
    new_centres = [average([vectors[i] for i in g]) if g else centres[k] for k, g in enumerate(groups)]
    if new_centres == centres:
        break
    centres = new_centres

for k, group in enumerate(groups, 1):
    print(f"Group {k} ({len(group)} messages)")
    for i in group:
        print(f"   {texts[i][:85]}")
    print()
