"""Chapter 1: talk to a language model running on your own laptop.

Run:  python ch01_chat.py "Your question here"
"""
import sys

from ama import chat

question = " ".join(sys.argv[1:]) or "In two sentences, what is Mobile Money (MoMo) in Ghana?"
print(chat(question)["message"]["content"])
