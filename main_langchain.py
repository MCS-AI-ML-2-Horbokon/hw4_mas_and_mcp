import argparse
import asyncio
from time import perf_counter
from uuid import uuid4

from langchain.agents import create_agent
from langchain_core.tools import StructuredTool
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from langgraph_supervisor import create_supervisor

from common import (
    call_tool,
    confirm_publication,
    publish,
    save_metrics,
    setup_tracing,
)
from config import (
    DEFAULT_QUESTION,
    MAX_RETRIES,
    MODEL,
    REASONING,
    TIMEOUT_SECONDS,
)
from guardrails import ALLOWLIST, SCHEMAS, check_input, redact_pii
from prompts import ROLES, SAFETY, SUPERVISOR_PROMPT

RECURSION_LIMIT = 50


class ReviewState(MessagesState):
    content: str
    publication: str


def agent_tools(role: str):
    tools = []
    for name in sorted(ALLOWLIST[role]):

        async def invoke(_name=name, **kwargs):
            return await call_tool(role, _name, kwargs)

        tools.append(
            StructuredTool.from_function(
                coroutine=invoke,
                name=name,
                description=f"MCP: {name}",
                args_schema=SCHEMAS[name],
            )
        )
    return tools


def build_graph(model):
    agents = [
        create_agent(
            model=model,
            tools=agent_tools(role),
            name=role,
            system_prompt=prompt + SAFETY,
        )
        for role, prompt in ROLES.items()
    ]
    supervisor = create_supervisor(
        agents=agents,
        model=model,
        prompt=SUPERVISOR_PROMPT + SAFETY,
        output_mode="full_history",
    )

    async def approval(state):
        content = redact_pii(str(state["messages"][-1].content))
        approved = interrupt(
            {"action": "publish_review", "name": "review", "content": content}
        )
        return {
            "content": content,
            "publication": await publish("review", content, approved),
        }

    graph = StateGraph(ReviewState)
    graph.add_node("review", supervisor.compile())
    graph.add_node("approval", approval)
    graph.add_edge(START, "review")
    graph.add_edge("review", "approval")
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=InMemorySaver())


async def run_test(question=DEFAULT_QUESTION):
    question = redact_pii(check_input(question))
    setup_tracing()
    model = ChatOpenRouter(
        model=MODEL,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS * 1000,  # ty:ignore[unknown-argument]
        reasoning=REASONING,
    )
    app = build_graph(model)
    config = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": RECURSION_LIMIT,
    }
    started = perf_counter()
    response = await app.ainvoke({"messages": [("user", question)]}, config)
    usage = {}
    for message in response["messages"]:
        for key, value in (getattr(message, "usage_metadata", None) or {}).items():
            if isinstance(value, int):
                usage[key] = usage.get(key, 0) + value
    save_metrics("langgraph", started, usage)
    if response.get("__interrupt__"):
        print(response["__interrupt__"][0].value["content"])
        approved = confirm_publication()
        response = await app.ainvoke(Command(resume=approved), config)
    print(response.get("publication", ""))
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    asyncio.run(run_test(parser.parse_args().question))
