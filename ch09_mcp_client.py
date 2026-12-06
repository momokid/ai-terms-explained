"""Chapter 9: connect to Ama's MCP server the way an AI app would.

The client starts the server, asks which tools it has, and calls two of them.

Run:  python ch09_mcp_client.py
Needs:  pip install "mcp>=2.3"
"""
import asyncio
import os
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

SERVER = StdioServerParameters(
    command=sys.executable,
    args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch09_mcp_server.py")],
)


async def main():
    async with Client(SERVER) as client:
        print(f"Connected to {client.server_info.name}, protocol version {client.protocol_version}\n")

        print("Tools the server offers:")
        for tool in (await client.list_tools()).tools:
            print(f"  {tool.name}: {tool.description}")

        print()
        for name, args in [("find_payment", {"transaction_id": "7781234567"}),
                           ("get_order", {"order_id": "1043"})]:
            result = await client.call_tool(name, args)
            print(f"{name}({args})\n  -> {result.content[0].text}")


asyncio.run(main())
