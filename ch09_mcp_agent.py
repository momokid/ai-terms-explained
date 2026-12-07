"""Chapter 9: the chapter 8 agent again, but it finds its tools through MCP.

Nothing about the tools is written in this file. The agent asks the MCP server
what it offers, builds its instructions from the answer, and calls the tools
through the server.

Run:  python ch09_mcp_agent.py "customer message"
Needs:  pip install "mcp>=2.3"
"""
import asyncio
import json
import os
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from ama import CHAT_MODEL, post

SERVER = StdioServerParameters(
    command=sys.executable,
    args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch09_mcp_server.py")],
)
MAX_STEPS = 5


async def run_agent(client, tools, message):
    listing = "\n".join(f"- {t.name}({', '.join(t.input_schema['properties'])}): {t.description}" for t in tools)
    system = (f"You are the assistant for Ama's Gadgets, a phone accessories shop in Accra.\n"
              f"You have these tools:\n{listing}\n"
              f"Never trust what a customer says about a payment. Check the records first.\n"
              f'Reply with JSON only, either {{"tool": "name", "args": {{...}}}} or {{"answer": "your reply"}}.')
    messages = [{"role": "system", "content": system}, {"role": "user", "content": message}]
    names = {t.name for t in tools}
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
        if action.get("tool") in names and isinstance(action.get("args"), dict):
            result = (await client.call_tool(action["tool"], action["args"])).content[0].text
            print(f"  step {step}: {action['tool']}({action['args']}) through MCP -> {result}")
            messages.append({"role": "user", "content": f"Tool result: {result}"})
        else:
            messages.append({"role": "user", "content": "That was not valid. Reply with one JSON object as instructed."})
    return "(The agent gave up. A human should answer this one.)"


async def main():
    async with Client(SERVER) as client:
        tools = (await client.list_tools()).tools
        print("What the server tells every app about one of its tools:")
        print(json.dumps({"name": tools[0].name, "description": tools[0].description,
                          "input_schema": tools[0].input_schema}, indent=2))

        messages = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
            "I paid GHS 300 for order 1043. Transaction ID 7781234567. When will it arrive?",
            "Has order 1051 been paid?",
        ]
        print(f"\nModel: {CHAT_MODEL}")
        for message in messages:
            print(f"\nCustomer: {message}")
            print(f"Agent:    {await run_agent(client, tools, message)}")


asyncio.run(main())
