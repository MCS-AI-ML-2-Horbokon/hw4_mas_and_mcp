from alphaxiv import AlphaXivClient
from fastmcp import FastMCP
from pydantic import BaseModel, Field

PAPERS_LIMIT = 3

mcp = FastMCP("Unofficial Alphaxiv MCP")

class SearchResult(BaseModel):
    paper_id: str = Field(description="Arxiv ID")
    title: str = Field(description="Title")

class PaperResult(BaseModel):
    paper_id: str = Field(description="Arxiv ID")
    abstract: str = Field(description="Abstract")
    summary: str | None = Field(description="Summary")

@mcp.tool
async def search_papers(query: str) -> list[SearchResult]:
    """Search for papers"""
    client = AlphaXivClient.from_saved_api_key()
    papers = await client.search.papers(query=query)
    return [
        SearchResult(
            paper_id=paper.paper_id,
            title=paper.title,
        )
        for paper in papers[:PAPERS_LIMIT]
    ]

@mcp.tool
async def find_similar_papers(paper_id: str) -> list[PaperResult]:
    """Find similar papers"""
    client = AlphaXivClient.from_saved_api_key()
    papers = await client.papers.similar(identifier=paper_id, limit=PAPERS_LIMIT)
    return [
        PaperResult(
            paper_id=paper.paper_id,
            abstract=paper.abstract,
            summary=paper.summary
        )
        for paper in papers
    ]

if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="localhost",
        port=8000
    )
