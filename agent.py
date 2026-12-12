"""Tool-calling loop: the SLM (Ollama) decides which MCP tool to call, the code only runs the loop.

Try it on one message:
  python agent.py "I drew The Tower reversed. What now?"
  python agent.py "..." --model qwen3:4b --max-steps 25

At each step the SLM sees the system prompt, the tool descriptions, the conversation so far and the results of the
tools it already called. It picks one action: call a tool, ask the user (plain text), or write the final answer
(plain text). Code never decides what comes next. Safeguards: a step limit, tool errors returned as text.
"""
import argparse
import asyncio
import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent / "tarot_server.py"

SYSTEM_PROMPT = (
    "You are a tarot reading assistant. You do not draw cards, the user tells you the cards from their own deck, "
    "with orientation and position. Your goal is to give one connected reading in which every card is interpreted "
    "through its position and orientation and related to the other cards, ending with a short summary. "
    "Use the available tools to get facts. Never invent card meanings, always use what the tools return. "
    "Rules: If you do not know the spread, either ask the user or choose one with the tools. "
    "Cards must be validated before they are interpreted. If validation fails, ask the user to fix the problem. "
    "If the user shares personal details, store them and use them to personalize the reading. "
    "If the reading needs context that is missing and it matters, you may ask one short question, otherwise continue. "
    "A reading is complete only after it is saved, so it can be reused for follow-ups. "
    "For a follow-up, restore the saved reading first, and only look up more information if the question needs "
    "something that is not already in the reading. "
    "If the question is not about tarot or the reading, answer briefly without tools. "
    "You can call tools one after another, and you decide when you have enough information to answer."
)

BASELINE_PROMPT = (
    "You are a tarot reading assistant. The user tells you their cards with orientation and position. "
    "Give one connected reading in which every card is interpreted through its position and orientation and "
    "related to the other cards, ending with a short summary."
)


# ---------------------------------------------------------------- SLM (Ollama)
def strip_think(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.split("</think>")[-1].strip()


class OllamaLLM:
    def __init__(self, model="qwen3:4b", host="http://localhost:11434", num_ctx=16384, temperature=0.0, think="off"):
        self.model, self.host, self.num_ctx, self.temperature, self.think = model, host.rstrip("/"), num_ctx, temperature, think

    def check(self):
        """Fail early with a clear message if Ollama isn't running or the model isn't pulled."""
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=5).json()
        except Exception:
            sys.exit(f"Can't reach Ollama at {self.host}. Install it from ollama.com and make sure it is running.")
        names = [m["name"] for m in tags.get("models", [])]
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            sys.exit(f"Model '{self.model}' is not pulled. Run:  ollama pull {self.model}\nPulled models: {names}")

    def chat(self, messages, tools=None):
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": self.temperature, "seed": 42, "num_ctx": self.num_ctx}}
        if self.think != "default":
            body["think"] = self.think == "on"
        if tools:
            body["tools"] = tools
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=900)
        r.raise_for_status()
        msg = r.json()["message"]
        msg["content"] = strip_think(msg.get("content"))
        msg.pop("thinking", None)
        return msg


# ---------------------------------------------------------------- MCP client
def simplify(node, defs):
    """MCP tool schemas use $ref and anyOf (optional params). Small models cope better with a flat schema."""
    if isinstance(node, list):
        return [simplify(x, defs) for x in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return simplify(defs[node["$ref"].split("/")[-1]], defs)
    if "anyOf" in node:
        opts = [simplify(o, defs) for o in node["anyOf"] if o.get("type") != "null"]
        if len(opts) > 1 and all(o.get("type") in ("string", "integer", "number") for o in opts):
            merged = {"type": "string"}  # e.g. a position given as a name ("Past") or a number
        else:
            merged = dict(opts[0]) if opts else {}
        if node.get("description"):
            merged["description"] = node["description"]
        return merged
    out = {}
    for k, v in node.items():
        if k in ("title", "default", "$defs"):
            continue
        out[k] = {name: simplify(p, defs) for name, p in v.items()} if k == "properties" else simplify(v, defs)
    return out


class ToolClient:
    def __init__(self, session):
        self.session = session

    async def tools(self):
        out = []
        for t in (await self.session.list_tools()).tools:
            schema = t.inputSchema or {"type": "object", "properties": {}}
            out.append({"type": "function", "function": {
                "name": t.name, "description": (t.description or "").strip(),
                "parameters": simplify(schema, schema.get("$defs", {}))}})
        return out

    async def call(self, name, arguments):
        """Errors come back as text, so the SLM can react to them instead of the system crashing."""
        try:
            res = await self.session.call_tool(name, arguments)
        except Exception as e:
            return f"Tool error: {e}"
        text = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        return f"Tool error: {text}" if res.isError else text


@contextlib.asynccontextmanager
async def server_session():
    """Starts a fresh tarot_server.py (the server keeps its state in memory, so one per example)."""
    errlog = sys.stderr if os.environ.get("TAROT_DEBUG") else open(os.devnull, "w")
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env=dict(os.environ))
    async with stdio_client(params, errlog=errlog) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield ToolClient(session)


# ---------------------------------------------------------------- the loop
def _args(a):
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            return {}
    return a if isinstance(a, dict) else {}


async def agent_loop(client, llm, user_message, max_steps=25, system=SYSTEM_PROMPT, on_call=None):
    tools = await client.tools()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_message}]
    trace = []
    for step in range(1, max_steps + 1):
        msg = await asyncio.to_thread(llm.chat, messages, tools)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:  # plain text: a question to the user or the final answer
            return {"final": msg.get("content", ""), "trace": trace, "steps": step, "stopped": "answer"}
        for call in calls:
            name = call["function"]["name"]
            args = _args(call["function"].get("arguments"))
            result = await client.call(name, args)
            trace.append({"step": step, "tool": name, "arguments": args, "result": result})
            if on_call:
                on_call(step, name, args, result)
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return {"final": "", "trace": trace, "steps": max_steps, "stopped": "max_steps"}


async def seed_reading(client, prev):
    """Follow-up examples start from a saved reading: store the fixed 'previous reading' on the fresh server.
    These setup calls are not part of the logged trajectory."""
    if prev.get("user_context"):
        await client.call("update_user_context", {"situation": prev["user_context"]})
    r = await client.call("validate_reading", {"spread_id": prev["spread"], "cards": prev["cards"]})
    if r != "ok":
        raise RuntimeError(f"previous_reading does not validate: {r}")
    summary = prev["interpretation"].split(". ")[0].rstrip(".") + "."
    r = await client.call("save_reading", {"spread_id": prev["spread"], "cards": prev["cards"],
                                           "interpretation": prev["interpretation"], "summary": summary})
    if "Saved" not in r:
        raise RuntimeError(f"could not save previous_reading: {r}")


def baseline_answer(llm, user_message, previous=None):
    """Plain prompt, no tools, no RAG. For follow-ups the earlier reading is pasted into the prompt."""
    text = user_message
    if previous:
        text = f"Earlier reading:\n{previous['interpretation']}\n\nFollow-up question: {user_message}"
    msg = llm.chat([{"role": "system", "content": BASELINE_PROMPT}, {"role": "user", "content": text}])
    return {"final": msg.get("content", ""), "trace": [], "steps": 1, "stopped": "answer"}


# ---------------------------------------------------------------- CLI
async def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--think", choices=["off", "on", "default"], default="off")
    a = ap.parse_args()
    llm = OllamaLLM(a.model, a.host, a.num_ctx, think=a.think)
    llm.check()

    def show(step, name, args, result):
        print(f"[{step}] {name}({json.dumps(args, ensure_ascii=False)[:150]})\n     -> {result[:150]!r}")

    t0 = time.time()
    async with server_session() as client:
        res = await agent_loop(client, llm, a.message, a.max_steps, on_call=show)
    print(f"\n--- {res['stopped']} after {res['steps']} steps, {time.time() - t0:.0f}s ---\n{res['final']}")


if __name__ == "__main__":
    asyncio.run(_main())