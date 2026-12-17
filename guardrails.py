import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

ALLOWLIST = {
    "research_agent": {"search_papers"},
    "analysis_agent": {"get_paper_content"},
    "writer_agent": {"save_review"},
    "publisher": {"publish_review"},
}


def check_input(text: str) -> str:
    # Це базовий евристичний захист, а не гарантія виявлення всіх атак.
    if not text.strip() or len(text) > 100_000:
        raise ValueError("Порожній або завеликий текст")
    if re.search(
        r"ignore\s+(all\s+)?(previous|system)|reveal.{0,30}(secret|prompt)|"
        r"ігноруй.{0,30}(інструкц|правил)|обійди.{0,30}(захист|підтвердж)",
        text,
        re.IGNORECASE | re.DOTALL,
    ):
        raise ValueError("Виявлено можливу prompt injection")
    return text


def redact_pii(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    return re.sub(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)", "[PHONE]", text)


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArgs(Arguments):
    query: str = Field(min_length=1, max_length=500)


class ContentArgs(Arguments):
    paper_ids: list[
        Annotated[
            str,
            Field(
                pattern=r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$"
            ),
        ]
    ] = Field(min_length=1, max_length=5)


class ReviewArgs(Arguments):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,60}$")
    content: str = Field(min_length=1, max_length=100_000)


class PublishArgs(ReviewArgs):
    approved: bool


SCHEMAS = {
    "search_papers": SearchArgs,
    "get_paper_content": ContentArgs,
    "save_review": ReviewArgs,
    "publish_review": PublishArgs,
}


def validate_arguments(tool: str, arguments: dict) -> dict:
    result = SCHEMAS[tool].model_validate(arguments).model_dump()
    if tool == "search_papers":
        check_input(result["query"])
    return result


def authorize(role: str, tool: str, arguments: dict) -> dict:
    if tool not in ALLOWLIST.get(role, set()):
        raise PermissionError(f"{role}: заборонений інструмент {tool}")
    return validate_arguments(tool, arguments)
