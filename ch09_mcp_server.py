"""Chapter 9: share Ama's shop tools with any AI app through MCP.

The agent in chapter 8 had its tools built in. An MCP server offers the same
tools in a standard way, so any MCP app (Claude Desktop, Claude Code, an IDE,
or your own client in ch09_mcp_client.py) can use them without new code.

You don't run this file yourself. An MCP app starts it and talks to it.
Needs:  pip install "mcp>=2.3"
"""
import json

from mcp.server import MCPServer

import shop

server = MCPServer("ama-shop", instructions="Look up orders and MoMo payments for Ama's Gadgets in Accra.")


@server.tool()
def get_order(order_id: str) -> str:
    """Look up an order's items, total and status."""
    return json.dumps(shop.get_order(order_id))


@server.tool()
def find_payment(transaction_id: str) -> str:
    """Check whether a MoMo payment really arrived, using the shop's own records."""
    return json.dumps(shop.find_payment(transaction_id))


if __name__ == "__main__":
    server.run()  # talks over stdin and stdout, so never print() in this file
