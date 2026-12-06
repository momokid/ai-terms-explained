"""Chapter 5: supervised learning. Teach a scam detector with labelled examples.

Ama labelled each message "scam" or "legit". We keep a third of them aside
for testing, learn from the rest, then check how well it does on messages
it has never seen.

The method (nearest centroid): average the embeddings of all scam messages,
and of all legit messages. A new message gets the label whose average it is
closest to.

Run:  python ch05_scam_detector.py
"""
from ama import cosine, embed, load_json

inbox = load_json("inbox.json")
vectors = embed([m["text"] for m in inbox])
examples = list(zip(inbox, vectors))

test = examples[::3]  # every third message is kept aside for testing
train = [e for i, e in enumerate(examples) if i % 3 != 0]


def average(vecs):
    return [sum(column) / len(vecs) for column in zip(*vecs)]


centroids = {
    label: average([v for m, v in train if m["label"] == label])
    for label in ("scam", "legit")
}


def predict(vector):
    return max(centroids, key=lambda label: cosine(vector, centroids[label]))


print(f"Learned from {len(train)} labelled messages. Testing on {len(test)} it has never seen:\n")
correct = 0
for message, vector in test:
    guess = predict(vector)
    correct += guess == message["label"]
    mark = "ok   " if guess == message["label"] else "WRONG"
    print(f"  {mark} said {guess:<5}  {message['text'][:80]}")
print(f"\nAccuracy: {correct}/{len(test)} ({correct / len(test):.0%})")

new_messages = [
    "Hello, this is MoMo office. Your wallet is on hold. Send your PIN to release it.",
    "Good morning, do you have a car charger for Samsung phones?",
    "I have sent the money for the earbuds, please check and deliver today.",
]
print("\nBrand new messages:")
for text, vector in zip(new_messages, embed(new_messages)):
    print(f"  {predict(vector):<5}  {text}")
