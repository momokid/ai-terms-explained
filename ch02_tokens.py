"""Chapter 2: see how a model splits text into tokens, and what that costs.

Run:  python ch02_tokens.py
"""
from ama import CHAT_MODEL, count_tokens, post

# Ollama shares the model's vocabulary, so we can split text ourselves.
info = post("/api/show", {"model": CHAT_MODEL, "verbose": True})["model_info"]
TOKENS = info["tokenizer.ggml.tokens"]
SCORES = info["tokenizer.ggml.scores"]
VOCAB = {token: i for i, token in enumerate(TOKENS)}
CONTEXT = next(v for k, v in info.items() if k.endswith(".context_length"))


def split_into_tokens(text):
    """Gemma-style splitting: start with single characters, then keep joining
    the neighbouring pair that makes the highest-scoring known token."""
    pieces = list(text.replace(" ", "▁"))  # the vocabulary writes spaces as ▁
    while True:
        best = None
        for i in range(len(pieces) - 1):
            joined = pieces[i] + pieces[i + 1]
            if joined in VOCAB and (best is None or SCORES[VOCAB[joined]] > best[0]):
                best = (SCORES[VOCAB[joined]], i)
        if best is None:
            break
        i = best[1]
        pieces[i:i + 2] = [pieces[i] + pieces[i + 1]]
    # Anything still unknown falls back to raw bytes, one token per byte.
    tokens = []
    for piece in pieces:
        tokens += [piece] if piece in VOCAB else [f"<0x{b:02X}>" for b in piece.encode()]
    return tokens


MESSAGES = [
    "Hi, is the iPhone 15 case still available?",
    "Hello madam, I mistakenly sent GHS 450 to your MoMo number.",
    "Thank you for your order. It will arrive tomorrow.",
    "Merci pour votre commande. Elle arrivera demain.",  # the same sentence in French
    "Gracias por su pedido. Llegará mañana.",  # and in Spanish
    "Kumasi 🙏🏾",
]

print(f"Model: {CHAT_MODEL}, vocabulary of {len(TOKENS):,} tokens, context window of {CONTEXT:,} tokens\n")
if info.get("tokenizer.ggml.model") != "llama":
    print("(This model uses a different kind of tokenizer, so only Ollama's counts are shown.)\n")

for text in MESSAGES:
    words = len(text.split())
    count = count_tokens(text)
    print(f"{text}\n  {words} words, {count} tokens")
    if info.get("tokenizer.ggml.model") == "llama":
        print("  " + " | ".join(split_into_tokens(text)))
    print()

# What a long complaint costs if you send it to a paid API.
complaint = (
    "Good afternoon. I ordered two phone cases and a 20W charger on Monday and paid with MoMo. "
    "The rider brought only one case and the charger, and the charger does not work at all. "
    "I have called the shop three times and nobody picked up. I want the missing case delivered "
    "and the charger replaced by Friday, or I want my money back. This is very disappointing."
)
PRICE_PER_MILLION = 3.00  # example price in US dollars for input tokens; check your provider
tokens = count_tokens(complaint)
print(f"A {len(complaint.split())}-word complaint is {tokens} tokens.")
print(f"At ${PRICE_PER_MILLION:.2f} per million tokens, reading 10,000 complaints like it costs "
      f"${tokens * 10_000 * PRICE_PER_MILLION / 1_000_000:.2f}.")
print(f"The model can hold about {CONTEXT // tokens} complaints like it in its context window at once.")
