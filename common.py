import json
import os
import sys
from pathlib import Path
from time import perf_counter

from fastmcp import Client
from langsmith import traceable
from pydantic import TypeAdapter

from config import MCP_URL, MODEL
from guardrails import (
    authorize,
    check_input,
    redact_pii,
)
from prompts import PUBLICATION_CONFIRMATION_PROMPT


@traceable(name="guarded_mcp_call", run_type="tool")
async def call_tool(role: str, tool: str, arguments: dict):
    try:
        arguments = authorize(role, tool, arguments)
    except (ValueError, PermissionError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    if "content" in arguments:
        arguments["content"] = redact_pii(arguments["content"])
    async with Client(MCP_URL) as client:
        result = await client.call_tool(tool, arguments)
    payload = result.data
    if payload is None:
        payload = [getattr(block, "text", "") for block in result.content]
    payload = TypeAdapter(object).dump_python(payload, mode="json")
    text = json.dumps(payload, ensure_ascii=False)
    return redact_pii(check_input(text))


def confirm_publication() -> bool:
    return input(PUBLICATION_CONFIRMATION_PROMPT).strip().lower() == "так"


@traceable(name="human_approved_publication")
async def publish(name: str, content: str, approved: bool):
    if approved is not True:
        return "Публікацію відхилено"
    content = redact_pii(content)
    return await call_tool(
        "publisher",
        "publish_review",
        {
            "name": name,
            "content": content,
            "approved": True,
        },
    )


def setup_tracing():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    os.environ.setdefault("LANGSMITH_PROJECT", "homework-4")
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com")
    os.environ.setdefault("LANGSMITH_TRACING", "true" if os.environ.get("LANGSMITH_API_KEY") else "false")


def save_metrics(framework: str, started: float, usage: dict):
    target = Path("results")
    target.mkdir(exist_ok=True)
    metrics = {
        "framework": framework,
        "model": MODEL,
        "seconds": round(perf_counter() - started, 3),
        "tokens": usage,
    }
    (target / f"{framework}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
