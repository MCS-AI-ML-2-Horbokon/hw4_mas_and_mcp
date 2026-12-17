from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.types import Command

import common
import main_langchain
from guardrails import ALLOWLIST, SCHEMAS


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_graph_routing_and_hitl(monkeypatch, approved):
    publications = []

    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    # Справжній supervisor виконує handoff, зокрема повторний пошук.
    roles = ["research_agent", "analysis_agent", "research_agent", "writer_agent"]
    messages = []
    for index, role in enumerate(roles):
        messages.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": f"transfer_to_{role}",
                            "args": {},
                            "id": f"handoff-{index}",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content=f"Результат {role}"),
            ]
        )
    messages.append(AIMessage(content="Фінальний огляд mail@example.com"))
    model = ScriptedModel(messages=iter(messages))

    async def publish(name, content, approved):
        if approved:
            publications.append(content)
        return "published" if approved else "denied"

    monkeypatch.setattr(main_langchain, "publish", publish)
    graph = main_langchain.build_graph(model)
    config = {"configurable": {"thread_id": "test"}}
    result = await graph.ainvoke({"messages": [("user", "FastRP")]}, config)
    handoffs = [
        call["name"]
        for message in result["messages"]
        for call in getattr(message, "tool_calls", [])
        if call["name"].startswith("transfer_to_")
    ]
    assert handoffs == [f"transfer_to_{role}" for role in roles]
    assert result["__interrupt__"]
    assert result["__interrupt__"][0].value["content"] == "Фінальний огляд [EMAIL]"
    assert not publications
    result = await graph.ainvoke(Command(resume=approved), config)
    assert bool(publications) == approved
    if approved:
        assert publications == ["Фінальний огляд [EMAIL]"]
    assert result["publication"] == ("published" if approved else "denied")


@pytest.mark.asyncio
async def test_declined_publication_never_calls_mcp(monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("MCP не має викликатися після відмови")

    monkeypatch.setattr(common, "call_tool", forbidden)
    assert await common.publish("review", "text", False) == "Публікацію відхилено"


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_returned_without_calling_mcp(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Некоректний виклик не має доходити до MCP")

    monkeypatch.setattr(common, "Client", forbidden)
    result = await common.call_tool(
        "analysis_agent",
        "get_paper_content",
        {"paper_ids": ["arxiv:1908.11512"]},
    )
    assert "error" in result


def test_crewai_wiring_without_paid_calls(monkeypatch):
    from crewai import Crew, Process

    import main_crewai

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")

    def kickoff(self):
        assert self.process == Process.hierarchical
        assert self.manager_agent.allow_delegation
        assert not self.manager_agent.tools
        assert len(self.tasks) == 1
        assert self.tasks[0].agent is None
        assert len(self.agents) == 3
        for agent in self.agents:
            assert {tool.name for tool in agent.tools} == ALLOWLIST[agent.role]
            assert not agent.allow_delegation
        return SimpleNamespace(raw="Огляд", token_usage=None)

    monkeypatch.setattr(Crew, "kickoff", kickoff)
    content, usage = main_crewai.run_crew("FastRP")
    assert content == "Огляд"
    assert not any(usage.values())


def test_crewai_manager_delegates_and_can_revisit_agents(monkeypatch):
    import json

    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion

    import main_crewai

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    roles = ["research_agent", "analysis_agent", "research_agent", "writer_agent"]
    replies = []
    for index, role in enumerate(roles):
        arguments = json.dumps(
            {
                "coworker": role,
                "task": f"Перевір матеріали огляду, уточнення {index}",
                "context": "Питання: FastRP; джерело: 1908.11512v1",
            },
            ensure_ascii=False,
        )
        replies.extend(
            [
                (
                    "Thought: Delegate the next step.\nAction: Delegate work to coworker\n"
                    f"Action Input: {arguments}\nThought: Simulated next step.\n"
                    "Final Answer: This result must not replace actual delegation."
                ),
                f"Final Answer: Результат {role}",
            ]
        )
    replies.append("Final Answer: Огляд mail@example.com")
    replies = iter(replies)
    prompts = []

    def completion(self, **kwargs):
        prompts.append(kwargs["messages"][0]["content"])
        return ChatCompletion(
            id=f"test-{len(prompts)}",
            created=0,
            model=common.MODEL,
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": next(replies)},
                }
            ],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    # Підміняємо тільки відповіді API: Crew та інструменти делегації справжні.
    monkeypatch.setattr(Completions, "create", completion)
    content, usage = main_crewai.run_crew("FastRP")
    assert content == "Огляд [EMAIL]"
    assert usage["total_tokens"] == 15 * len(prompts)
    expected_roles = [role for worker in roles for role in ("manager", worker)] + [
        "manager"
    ]
    assert len(prompts) == len(expected_roles)
    assert all(
        prompt.startswith(f"You are {role}.")
        for role, prompt in zip(expected_roles, prompts, strict=True)
    )


@pytest.mark.asyncio
async def test_langchain_tool_calls_real_mcp(monkeypatch):
    import server

    # MCP залишається справжнім, підміняється лише зовнішній arXiv API.
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def results(self, search):
            return iter(
                [
                    SimpleNamespace(
                        title="FastRP",
                        summary="Evidence",
                        get_short_id=lambda: "1910.03081v1",
                    )
                ]
            )

    monkeypatch.setattr(server.arxiv, "Client", FakeClient)
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    tool = main_langchain.agent_tools("research_agent")[0]
    result = await tool.ainvoke({"query": "FastRP"})
    import json

    assert json.loads(result)[0]["paper_id"] == "1910.03081v1"


def test_crewai_tool_calls_real_mcp(monkeypatch, tmp_path):
    import server
    from main_crewai import MCPTool

    monkeypatch.setattr(server, "__file__", str(tmp_path / "server.py"))
    monkeypatch.setattr(common, "MCP_URL", server.mcp)
    tool = MCPTool(
        name="save_review",
        description="MCP",
        role_name="writer_agent",
        args_schema=SCHEMAS["save_review"],
    )
    tool.to_structured_tool().invoke(
        {
            "name": "review",
            "content": "Огляд",
            "security_context": {"agent_fingerprint": {"id": "test"}},
        }
    )
    assert (tmp_path / "reviews/drafts/review.md").read_text(
        encoding="utf-8"
    ) == "Огляд"
