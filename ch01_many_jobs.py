"""Chapter 1: one foundation model, four different jobs.

The same model, with no extra training, is asked to check, summarise,
reply to and pull details out of one message from Ama's inbox.

Run:  python ch01_many_jobs.py
"""
from ama import CHAT_MODEL, chat

# A typical MoMo scam message (the number is fake).
MESSAGE = (
    "Hello madam, I mistakenly sent GHS 450 to your MoMo number. "
    "Please kindly send it back to 0240000000. My child is in the hospital. God bless you."
)

JOBS = {
    "Check": "Is this message likely a scam? Answer SCAM or SAFE, then give one short reason.",
    "Summarise": "Summarise this message in one sentence.",
    "Reply": "Write a short, polite reply from a small phone-accessories shop in Accra.",
    "Extract": "List the amount, the phone number and what the sender wants, as three short lines.",
}

print(f"Model: {CHAT_MODEL}\n")
for job, instruction in JOBS.items():
    reply = chat(f"{instruction}\n\nMessage:\n{MESSAGE}")
    seconds = reply["total_duration"] / 1e9  # Ollama reports nanoseconds
    print(f"=== {job} ({seconds:.1f}s, {reply['eval_count']} tokens written) ===")
    print(reply["message"]["content"].strip(), "\n")
