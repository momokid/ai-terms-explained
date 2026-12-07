"""Chapter 5: a fairer test of the scam detector, and a race against the chat model.

1. Split the 40 labelled messages into three parts. Train on two, test on the third,
   three times over, so every message is tested once by a detector that never saw it.
2. Ask the chat model the same question about all 40 messages, with no training at all.

Run:  python ch05_compare.py
"""
import time

from ama import CHAT_MODEL, EMBED_MODEL, chat, cosine, embed, load_json

inbox = load_json("inbox.json")


def average(vecs):
    return [sum(column) / len(vecs) for column in zip(*vecs)]


def report(name, guesses, seconds):
    table = {(want, got): 0 for want in ("scam", "legit") for got in ("scam", "legit")}
    for message, guess in zip(inbox, guesses):
        table[message["label"], guess] += 1
    right = table["scam", "scam"] + table["legit", "legit"]
    print(f"\n{name}: right {right} of {len(inbox)}, {seconds / len(inbox):.2f} s per message")
    print(f"  scams caught {table['scam', 'scam']}, scams missed {table['scam', 'legit']}, "
          f"real customers flagged as scam {table['legit', 'scam']}")
    for message, guess in zip(inbox, guesses):
        if guess != message["label"]:
            print(f"  WRONG said {guess:<5} {message['text'][:75]}")


# 1. The embedding detector, tested on every message once.
start = time.time()
vectors = embed([m["text"] for m in inbox])
guesses = [None] * len(inbox)
for fold in range(3):
    train = [(m, v) for i, (m, v) in enumerate(zip(inbox, vectors)) if i % 3 != fold]
    centroids = {label: average([v for m, v in train if m["label"] == label]) for label in ("scam", "legit")}
    for i in range(fold, len(inbox), 3):
        guesses[i] = max(centroids, key=lambda label: cosine(vectors[i], centroids[label]))
report(f"Embedding detector ({EMBED_MODEL} plus averages)", guesses, time.time() - start)

# 2. The chat model with a prompt and no training.
PROMPT = "Is this message to a phone shop likely a scam? Answer SCAM or SAFE only.\n\nMessage:\n{}"
start = time.time()
answers = [chat(PROMPT.format(m["text"]), options={"temperature": 0, "num_predict": 5})["message"]["content"] for m in inbox]
guesses = ["scam" if "SCAM" in a.upper() else "legit" for a in answers]
report(f"Chat model ({CHAT_MODEL}, prompt only)", guesses, time.time() - start)
