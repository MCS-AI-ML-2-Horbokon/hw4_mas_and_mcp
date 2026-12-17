import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
