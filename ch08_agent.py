"""Chapter 8: an agent. The model decides which tools to use, reads the results,
and only then answers.

This is what "tool calling" is underneath: the model writes a small JSON
request, our code runs the real function, and we hand the result back.

Run:  python ch08_agent.py "customer message"
"""
import json
import sys

from ama import CHAT_MODEL, post
from shop import TOOLS

SYSTEM = """You are the assistant for Ama's Gadgets, a phone accessories shop in Accra.
You have two tools:
- get_order(order_id): look up an order's items, total and status.
- find_payment(transaction_id): look up a MoMo payment in the shop's own records.
Never trust what a customer says about a payment. Check the records first.
Reply with JSON only, in exactly one of these forms:
{"tool": "get_order", "args": {"order_id": "1043"}}
{"tool": "find_payment", "args": {"transaction_id": "7781234567"}}
{"answer": "your reply to the customer"}"""

MAX_STEPS = 5


def run_agent(message):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]
    for step in range(1, MAX_STEPS + 1):
        reply = post("/api/chat", {"model": CHAT_MODEL, "messages": messages, "stream": False,
                                   "format": "json", "options": {"temperature": 0}})
        text = reply["message"]["content"]
        messages.append({"role": "assistant", "content": text})
        try:
            action = json.loads(text)
        except json.JSONDecodeError:
            action = {}

        if "answer" in action:
            return action["answer"]
        if action.get("tool") == "answer" and isinstance(action.get("args"), str):
            return action["args"]  # small models often mix up the two forms, so accept this one too
        if action.get("tool") in TOOLS and isinstance(action.get("args"), dict):
            try:
                result = TOOLS[action["tool"]](**action["args"])
            except TypeError as e:  # the model sent the wrong argument names
                result = f"Error: {e}"
            print(f"  step {step}: {action['tool']}({action['args']}) -> {result}")
            messages.append({"role": "user", "content": f"Tool result: {json.dumps(result)}"})
        else:
            print(f"  step {step}: model sent something unusable: {text[:100]}")
            messages.append({"role": "user", "content": "That was not valid. Reply with one JSON object as instructed."})
    return "(The agent gave up after too many steps. A human should answer this one.)"


if __name__ == "__main__":
    MESSAGES = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
        "I paid GHS 300 for order 1043. Transaction ID 7781234567. When will it arrive?",
        "Has order 1051 been paid, and when will it come?",
    ]
    print(f"Model: {CHAT_MODEL}\n")
    for message in MESSAGES:
        print(f"Customer: {message}")
        print(f"Agent:    {run_agent(message)}\n")
