"""Ama's shop records, as tools an AI can call. Used by the agent (chapter 8) and the MCP server (chapter 9)."""
from ama import load_json


def get_order(order_id):
    """Look up an order's items, total and status."""
    order = load_json("orders.json").get(str(order_id).strip())
    return order or f"No order {order_id} found."


def find_payment(transaction_id):
    """Look up a MoMo payment in the shop's own merchant records."""
    payment = load_json("payments.json").get(str(transaction_id).strip())
    return payment or f"No payment with transaction ID {transaction_id} has been received."


TOOLS = {"get_order": get_order, "find_payment": find_payment}
