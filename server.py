import asyncio
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import arxiv
import httpx
from fastmcp import FastMCP
from pydantic import BaseModel, Field

from guardrails import check_input, redact_pii, validate_arguments

PAPERS_LIMIT = 5
RETRY_LIMIT = 3

mcp = FastMCP("Arxiv MCP")

class PaperResult(BaseModel):
    paper_id: str = Field(description="Arxiv ID")
    title: str = Field(description="Title")
    abstract: str = Field(description="Abstract")

class PaperContent(PaperResult):
    content: str = Field(description="Очищений фрагмент тексту статті, до 12000 символів")


@mcp.tool
async def search_papers(query: str) -> list[PaperResult]:
    """Search for papers"""
    validate_arguments("search_papers", {"query": query})
    client = arxiv.Client(num_retries=RETRY_LIMIT)
    search = arxiv.Search(
        query=query,
        max_results=PAPERS_LIMIT,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = await asyncio.to_thread(lambda: list(client.results(search)))
    return [
        PaperResult(
            paper_id=paper.get_short_id(),
            title=paper.title,
            abstract=paper.summary
        )
        for paper in papers
    ]

async def download_paper(paper_id: str) -> str:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        paper_id = quote(paper_id, safe="")
        response = await client.get(f"https://arxiv.org/html/{paper_id}")
        response.raise_for_status()
        return response.text

@mcp.tool
async def get_paper_content(paper_ids: list[str]) -> list[PaperContent]:
    """Get paper content"""
    validate_arguments("get_paper_content", {"paper_ids": paper_ids})
    client = arxiv.Client(num_retries=RETRY_LIMIT)
    search = arxiv.Search(
        id_list=paper_ids,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    papers = await asyncio.to_thread(lambda: list(client.results(search)))
    return [
        PaperContent(
            paper_id=paper.get_short_id(),
            title=paper.title,
            abstract=paper.summary,
            content=await readable_content(paper.get_short_id())
        )
        for paper in papers
    ]


class PaperText(HTMLParser):
    # Прибираємо розмітку й виконуваний вміст перед передаванням агенту.
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


async def readable_content(paper_id: str) -> str:
    try:
        parser = PaperText()
        parser.feed(await download_paper(paper_id))
        text = " ".join(" ".join(parser.parts).split())[:12_000]
        return "Фрагмент повного тексту (до 12000 символів):\n" + redact_pii(check_input(text))
    except (httpx.HTTPError, ValueError):
        return "Повний текст недоступний або заблокований guardrail. Не робіть висновків лише за анотацією."


def write_review(folder: str, name: str, content: str) -> str:
    root = Path(__file__).parent / "reviews" / folder
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{name}.md"
    target.write_text(redact_pii(content), encoding="utf-8")
    return str(target)


@mcp.tool
async def save_review(name: str, content: str) -> str:
    """Зберегти чернетку огляду в дозволеному каталозі."""
    validate_arguments("save_review", {"name": name, "content": content})
    return write_review("drafts", name, content)


@mcp.tool
async def publish_review(name: str, content: str, approved: bool) -> str:
    """Опублікувати саме той огляд, який підтвердила людина."""
    validate_arguments(
        "publish_review",
        {"name": name, "content": content, "approved": approved},
    )
    if approved is not True:
        raise PermissionError("Немає підтвердження для цього огляду")
    return write_review("published", name, content)



async def test():
    response = await get_paper_content(["1910.03081v1"])
    print(response)

if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="localhost",
        port=8000
    )
