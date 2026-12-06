"""Chapter 7: retrieval-augmented generation (RAG).

1. Split Ama's policy document into sections.
2. Embed every section.
3. For each question, find the two closest sections (retrieval).
4. Give those sections to the model with the question (augmented generation).

We ask every question twice, without and with the retrieved text, to compare.

Run:  python ch07_rag.py "your question"
"""
import os
import sys

from ama import DATA, chat, cosine, embed

with open(os.path.join(DATA, "policies.md"), encoding="utf-8") as f:
    sections = ["## " + part.strip() for part in f.read().split("## ")[1:]]
section_vectors = embed(sections)

questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
    "How much is delivery to Kumasi?",
    "My earbuds stopped working after two weeks. Can I get a replacement?",
    "I sent you a screenshot of my MoMo payment. Will you ship my order now?",
]

for question in questions:
    q_vector = embed([question])[0]
    best = sorted(zip(sections, section_vectors), key=lambda s: cosine(q_vector, s[1]), reverse=True)[:2]
    context = "\n\n".join(text for text, _ in best)

    without = chat(f"You answer customers for Ama's Gadgets, a phone accessories shop in Accra. "
                   f"Answer in two sentences.\n\nQuestion: {question}")
    with_rag = chat(f"You answer customers for Ama's Gadgets. Use ONLY the shop policy below. "
                    f"If the policy doesn't say, say you don't know. Answer in two sentences.\n\n"
                    f"Shop policy:\n{context}\n\nQuestion: {question}")

    print(f"QUESTION: {question}")
    print(f"Retrieved: {', '.join(text.splitlines()[0][3:] for text, _ in best)}")
    print(f"WITHOUT RAG: {without['message']['content'].strip()}")
    print(f"WITH RAG:    {with_rag['message']['content'].strip()}\n")
