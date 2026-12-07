"""Chapter 2: questions that look easy to us and are hard for a model that reads tokens.

Each question runs five times, at the model's default settings.

Run:  python ch02_pieces.py
"""
from ama import CHAT_MODEL, chat

QUESTIONS = [
    ("How many times does the letter o appear in the word MoMo? Answer with a number only.", "2"),
    ("How many letters are in the word Kumasi? Answer with a number only.", "6"),
    ("Ama sold 3 phone cases at GHS 85 each and 2 chargers at GHS 120 each. "
     "What is the total? Answer with the amount only.", "GHS 495"),
]

print(f"Model: {CHAT_MODEL}\n")
for question, right in QUESTIONS:
    answers = [chat(question, options={"num_predict": 20})["message"]["content"].strip() for _ in range(5)]
    score = sum(a.replace(",", "") in (right, right.replace("GHS ", "")) for a in answers)
    print(f"{question}\n  Answers: {', '.join(answers)}\n  Right answer: {right}. Right {score} of 5 times.\n")
