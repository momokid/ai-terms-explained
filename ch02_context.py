"""Chapter 2: what happens when a conversation is bigger than the context window.

A shop note goes first, then ten customer messages, then one question about the note.
We run it with a window big enough for everything, then with a window that is too small.
The window here is tiny on purpose, so it runs fast. A real one is thousands of tokens,
and the same thing happens when a long chat outgrows it.

Run:  python ch02_context.py
"""
from ama import CHAT_MODEL, load_json, post

NOTE = "Shop note for the assistant: delivery to Kumasi costs GHS 45 and takes two days."
QUESTION = "How much does delivery to Kumasi cost? Answer with the price only."
INBOX = [m["text"] for m in load_json("inbox.json")]


def ask(num_ctx, note_role="user"):
    messages = [{"role": note_role, "content": NOTE}]
    messages += [{"role": "user", "content": text} for text in INBOX[:10]]
    messages.append({"role": "user", "content": QUESTION})
    reply = post("/api/chat", {
        "model": CHAT_MODEL, "messages": messages, "stream": False,
        "options": {"temperature": 0, "num_ctx": num_ctx},  # num_ctx: the window Ollama sets up
        "keep_alive": 0,  # unload afterwards, so a cached copy can't change the token counts
    })
    return reply["prompt_eval_count"], reply["message"]["content"].strip()


print(f"Model: {CHAT_MODEL}\nQuestion: {QUESTION}\n")
for num_ctx, role in [(2048, "user"), (256, "user"), (256, "system")]:
    read, answer = ask(num_ctx, role)
    where = "as a system message" if role == "system" else "as the first message"
    print(f"Window {num_ctx:>5,}, note {where:<21} the model read {read:>3} tokens. Answer: {answer}")
