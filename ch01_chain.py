"""Chapter 1: each request starts fresh, so pass what you learned into the next one.

Step 1 asks the model whether a message is a scam. Step 2 writes a reply,
once without that verdict and once with it, three times each.

Run:  python ch01_chain.py
"""
from ama import CHAT_MODEL, chat

MESSAGE = (
    "Hello madam, I mistakenly sent GHS 450 to your MoMo number. "
    "Please kindly send it back to 0240000000. My child is in the hospital. God bless you."
)
REPLY = "Write a short, polite reply from a small phone-accessories shop in Accra."

check = chat(f"Is this message likely a scam? Answer SCAM or SAFE, then give one short reason.\n\nMessage:\n{MESSAGE}")
verdict = check["message"]["content"].strip()
print(f"Model: {CHAT_MODEL}\n\nStep 1, the check:\n{verdict}\n")

for label, prompt in [
    ("WITHOUT the verdict", f"{REPLY}\n\nMessage:\n{MESSAGE}"),
    ("WITH the verdict", f"{REPLY}\n\nOur scam check said:\n{verdict}\n\n"
                         f"If it is a scam, do not send any money and do not promise to.\n\nMessage:\n{MESSAGE}"),
]:
    print(f"=== Step 2, reply {label} ===")
    for run in range(1, 4):
        print(f"--- run {run}\n{chat(prompt)['message']['content'].strip()}\n")
