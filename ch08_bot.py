"""Chapter 8: a classic chatbot. Fixed rules, no thinking, no tools.

Run:  python ch08_bot.py
"""
RULES = [
    (("open", "close", "hours"), "We open Monday to Friday 8am to 6pm, and Saturday 9am to 4pm."),
    (("deliver", "delivery", "arrive"), "Delivery in Accra costs GHS 25. Delivery to Kumasi costs GHS 45."),
    (("order", "paid", "payment"), "Please send your order number and our team will get back to you."),
]
MENU = "Sorry, I didn't understand. Reply 1 for opening hours, 2 for delivery, 3 for orders."


def bot(message):
    words = message.lower()
    for keywords, answer in RULES:
        if any(k in words for k in keywords):
            return answer
    return MENU


MESSAGES = [
    "I paid GHS 300 for order 1043. Transaction ID 7781234567. When will it arrive?",
    "Has order 1051 been paid, and when will it come?",
    "What time do you close on Saturday?",
    "Thanks a lot! The earbuds are lovely.",
]
for message in MESSAGES:
    print(f"Customer: {message}\nBot:      {bot(message)}\n")
