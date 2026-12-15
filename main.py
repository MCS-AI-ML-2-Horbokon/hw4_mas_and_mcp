import asyncio

import langsmith
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.messages import HumanMessage
from langchain_openrouter import ChatOpenRouter
from langgraph_supervisor import create_supervisor

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-6-luna"
TIMEOUT = 60_000 # ms
MAX_RETRIES = 1
REASONING_EFFORT = "low"
REASONING_SUMMARY = "auto"

async def run_test():
    langsmith_client = langsmith.Client(
        api_url="https://eu.api.smith.langchain.com"
    )

    langsmith.configure(
        client=langsmith_client,
        project_name="homework-4",
        enabled=True
    )

    model = ChatOpenRouter(
        model=MODEL,
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT,  # ty:ignore[unknown-argument]
        reasoning={
            "effort": REASONING_EFFORT,
            "summary": REASONING_SUMMARY
        }
    )

    async with MCPAdapter("http://localhost:8000/mcp") as adapter:
        research_tools = await adapter.list_tools()
        research_agent = create_agent(
            model=model,
            tools=research_tools,
            name="research_agent",
            system_prompt=(
                "You are research agent."
                "Your task is to find and provide all necessary details on topic."
                "You have to use provided tools to find papers on topic, then check similar papers"
            )
        )

        workflow = create_supervisor(
            model=model,
            agents=[research_agent],
            prompt="You are helpful assistant. You should use `research_agent` to get additional information before generating final answer to the user"
        )

        app = workflow.compile()

        messages = [
            HumanMessage("Explain how FastRP works in two sentences.")
        ]

        response = await app.ainvoke({ "messages": messages })

    for message in response["messages"]:
        print(message)


if __name__ == "__main__":
    asyncio.run(run_test())
