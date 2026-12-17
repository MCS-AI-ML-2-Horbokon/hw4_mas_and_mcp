import argparse
import asyncio
import os
from time import perf_counter

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from pydantic import BaseModel, Field, create_model, field_validator

from common import (
    call_tool,
    confirm_publication,
    publish,
    save_metrics,
    setup_tracing,
)
from config import (
    BASE_URL,
    DEFAULT_QUESTION,
    MAX_RETRIES,
    MODEL,
    REASONING,
    TIMEOUT_SECONDS,
)
from guardrails import ALLOWLIST, SCHEMAS, check_input, redact_pii
from prompts import MANAGER_PROMPT, ROLES, SAFETY

PROVIDER = "openai"
MAX_ITER = 6
MANAGER_MAX_ITER = 12
STOP_WORDS = ["\nObservation:", "\nThought:"]


class MCPTool(BaseTool):
    role_name: str
    args_schema: type[BaseModel]

    @field_validator("args_schema")
    @classmethod
    def accept_crew_metadata(cls, schema):
        # CrewAI додає службові метадані; до MCP вони не передаються.
        return create_model(
            f"Crew{schema.__name__}",
            __base__=schema,
            security_context=(dict, Field(default_factory=dict, exclude=True)),
        )

    def _run(self, **kwargs):
        return asyncio.run(call_tool(self.role_name, self.name, kwargs))


@traceable(name="crewai_task")
def task_completed(output):
    return {"agent": output.agent, "output": redact_pii(output.raw)}


@traceable(name="crewai_review")
def run_crew(question: str):
    llm = LLM(
        model=MODEL,
        provider=PROVIDER,
        base_url=BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=MAX_RETRIES,
        timeout=TIMEOUT_SECONDS,
        stop=STOP_WORDS,
        extra_body={"reasoning": REASONING},
    )
    llm.client = wrap_openai(llm.client)
    agents = []
    for role, prompt in ROLES.items():
        tools = [
            MCPTool(
                name=name,
                description=f"MCP: {name}",
                role_name=role,
                args_schema=SCHEMAS[name],
            )
            for name in sorted(ALLOWLIST[role])
        ]
        agent = Agent(
            role=role,
            goal=prompt,
            backstory=prompt + SAFETY,
            llm=llm,
            tools=tools,
            allow_delegation=False,
            max_iter=MAX_ITER,
        )
        agents.append(agent)
    manager = Agent(
        role="manager",
        goal=MANAGER_PROMPT,
        backstory="Керуєш командою дослідників і перевіряєш їхні результати." + SAFETY,
        llm=llm,
        allow_delegation=True,
        max_iter=MANAGER_MAX_ITER,
    )
    crew = Crew(
        agents=agents,
        tasks=[
            Task(
                description=f"Підготуй огляд наукових статей для питання: {question}",
                expected_output="Огляд українською: відповідь, докази, посилання на arXiv, обмеження та збережена чернетка.",
            ),
        ],
        manager_agent=manager,
        process=Process.hierarchical,
        task_callback=task_completed,
        verbose=False,
        tracing=False,
    )
    result = crew.kickoff()
    # Усі агенти використовують одну LLM, тому враховуємо її usage лише раз.
    usage = llm.get_token_usage_summary().model_dump()
    return redact_pii(result.raw), usage


def run_test(question=DEFAULT_QUESTION):
    question = redact_pii(check_input(question))
    setup_tracing()
    started = perf_counter()
    content, usage = run_crew(question)
    save_metrics("crewai", started, usage)
    print(content)
    approved = confirm_publication()
    print(asyncio.run(publish("review", content, approved)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    run_test(parser.parse_args().question)
