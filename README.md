# AI Terms, Explained

The companion code for [AI Terms, Explained](https://anwarverse.com/articles/ai-terms-explained), a series on anwarverse.com that teaches AI engineering through one story. Ama runs a small phone accessories shop in Accra, and her inbox is full of questions, complaints and MoMo scams. Chapter by chapter, you build her an AI assistant on your own laptop.

Everything runs locally and for free with [Ollama](https://ollama.com). Chapters 1 to 8 and 10 use only the Python standard library, so there is nothing to install with pip until chapter 9.

## What you need

1. Python 3.10 or newer
2. Ollama, installed and running
3. Three small models, about 2.5 GB in total

```bash
ollama pull gemma3:1b         # the language model
ollama pull moondream         # a model that can see images
ollama pull all-minilm        # turns text into embeddings
```

If your laptop is stronger, try a bigger model for the chat chapters. Every script reads the same setting.

```bash
set AMA_CHAT_MODEL=gemma3:4b       # Windows
export AMA_CHAT_MODEL=gemma3:4b    # macOS and Linux
```

## The chapters

Run every script from this folder.

| Chapter | What you learn | Run |
| --- | --- | --- |
| 1 | Language models, LLMs and foundation models | `python ch01_chat.py`, `python ch01_inside.py`, `python ch01_many_jobs.py` and `python ch01_chain.py` |
| 2 | Tokens and the context window | `python ch02_tokens.py`, `python ch02_pieces.py` and `python ch02_context.py` |
| 3 | Self-supervised learning, auto-regressive and masked models, temperature | `python ch03_self_supervised.py`, `python ch03_next_token.py` and `python ch03_temperature.py` |
| 4 | Embeddings and search by meaning | `python ch04_embeddings.py "your search"` and `python ch04_limits.py` |
| 5 | Supervised and unsupervised learning, with a MoMo scam detector | `python ch05_scam_detector.py`, `python ch05_compare.py` and `python ch05_group_messages.py` |
| 6 | Multimodal models reading a payment screenshot | `python ch06_read_screenshot.py` and `python ch06_tricks.py` |
| 7 | Retrieval-augmented generation (RAG) | `python ch07_rag.py "your question"` and `python ch07_tests.py` |
| 8 | Bots compared with agents | `python ch08_bot.py`, `python ch08_agent.py` and `python ch08_tests.py` |
| 9 | MCP, the Model Context Protocol | `pip install -r requirements.txt`, then `python ch09_mcp_client.py` and `python ch09_mcp_agent.py` |
| 10 | Fine-tuning, and trying few-shot prompts first | `python ch10_prepare_data.py`, `python ch10_few_shot.py` and `python ch10_evaluate.py` |

## Use Ama's tools from Claude

The chapter 9 server works with any MCP app. Use the Python that has `mcp` installed, and the full path to this folder.

Claude Code:

```bash
claude mcp add ama-shop -- python /full/path/to/ai-terms-explained/ch09_mcp_server.py
```

Claude Desktop: open Settings, then Developer, then Edit Config, add this to `claude_desktop_config.json`, and restart the app.

```json
{
  "mcpServers": {
    "ama-shop": {
      "command": "python",
      "args": ["/full/path/to/ai-terms-explained/ch09_mcp_server.py"]
    }
  }
}
```

Then ask "Has order 1051 been paid?"

## The files

`ama.py` holds the small helpers every chapter uses. `shop.py` holds Ama's order and payment lookups. The `data` folder holds her inbox, shop policies, records and writing samples. All names, phone numbers and transaction IDs are made up, and `payment-screenshot.png` is a sample image, not a real receipt.

## A note on the models

Small models make mistakes, and the article shows them on purpose. A 1B model will invent prices, misread screenshots and mix up formats. That is part of the lesson. Bigger models make fewer mistakes, but not zero.
