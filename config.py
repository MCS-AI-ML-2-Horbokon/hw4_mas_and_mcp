import os

BASE_URL = "https://openrouter.ai/api/v1"
MCP_URL = os.environ.get("MCP_URL", "http://localhost:8000/mcp")
MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-6-luna")
REASONING = {"effort": "low", "summary": "auto"}
TIMEOUT_SECONDS = 60
MAX_RETRIES = 1
DEFAULT_QUESTION = "What is alpha in FastRP?"
