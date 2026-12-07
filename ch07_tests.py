"""Chapter 7: testing a RAG system where it usually breaks.

Each question runs at temperature 0 three ways. With no policy at all, with the two
closest policy sections (RAG), and with the whole policy pasted in.

Run:  python ch07_tests.py
"""
import os

from ama import DATA, chat, cosine, embed

with open(os.path.join(DATA, "policies.md"), encoding="utf-8") as f:
    document = f.read()
sections = ["## " + part.strip() for part in document.split("## ")[1:]]
section_vectors = embed(sections)

RULES = ("You answer customers for Ama's Gadgets. Use ONLY the shop policy below. "
         "If the policy doesn't say, say you don't know. Answer in two sentences.")


def answer(prompt):
    reply = chat(prompt, options={"temperature": 0, "num_predict": 80})
    return " ".join(reply["message"]["content"].split())


def with_policy(policy, question):
    return f"{RULES}\n\nShop policy:\n{policy}\n\nQuestion: {question}"


QUESTIONS = [
    "Do you deliver to Tamale?",  # the policy doesn't say
    "Are you open on Sunday?",
    "Can I pay when the rider brings my order?",  # the policy only answers this indirectly
]

for question in QUESTIONS:
    q_vector = embed([question])[0]
    scored = sorted(((cosine(q_vector, v), s) for s, v in zip(sections, section_vectors)), reverse=True)
    top_two = "\n\n".join(s for _, s in scored[:2])

    print(f"QUESTION: {question}")
    print("Retrieved: " + ", ".join(f"{s.splitlines()[0][3:]} ({score:.2f})" for score, s in scored[:2]))
    no_policy = f"You answer customers for Ama's Gadgets. Answer in two sentences.\n\nQuestion: {question}"
    print(f"  No policy:     {answer(no_policy)}")
    print(f"  Top two (RAG): {answer(with_policy(top_two, question))}")
    print(f"  Whole policy:  {answer(with_policy(document, question))}")
    print()
