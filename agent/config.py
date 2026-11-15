"""Central configuration: paths, LLM provider settings, and agent guardrail limits."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_DIR = ROOT / "data"
MANUALS_DIR = DATA_DIR / "manuals"
TELEMETRY_DIR = DATA_DIR / "telemetry"          # CSV logs the CSV-parser tool may read
RUNTIME_DIR = DATA_DIR / "runtime"              # datasets fetched from the live API, uploads
INDEX_DIR = DATA_DIR / "index"                  # RAG index cache
EVAL_DIR = DATA_DIR / "eval"
DB_PATH = DATA_DIR / "maintenance.db"           # entity memory, incidents, work orders, audit log
RESULTS_DIR = ROOT / "eval" / "results"

for _d in (MANUALS_DIR, TELEMETRY_DIR, RUNTIME_DIR, INDEX_DIR, EVAL_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Default model per provider (override with LLM_MODEL in .env).
DEFAULT_MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "google_genai": "gemini-2.5-flash",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4.1-mini",
    "ollama": "qwen2.5:7b",
    "heuristic": "fixed-workflow-planner",
}

API_KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@dataclass
class AgentLimits:
    """Guardrails that bound the ReAct loop (loop-failure resistance)."""
    max_steps: int = 10                 # max LLM reasoning turns per case
    max_tool_calls: int = 14            # hard cap on tool executions
    tool_timeout_s: float = 8.0         # per tool call
    max_tool_retries: int = 1           # automatic retry for transient tool errors
    max_duplicate_calls: int = 1        # identical (tool, args) allowed before being blocked
    max_blocked_calls: int = 3          # blocked/duplicate calls before the run is aborted
    max_consecutive_errors: int = 3     # consecutive failing tool calls before abort
    observation_char_limit: int = 3200  # truncate tool output sent back to the LLM


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower())
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    api_port: int = int(os.getenv("TELEMETRY_API_PORT", "8077"))
    use_dense_embeddings: bool = os.getenv("RAG_DENSE", "1") == "1"
    limits: AgentLimits = field(default_factory=AgentLimits)

    def __post_init__(self) -> None:
        if not self.model:
            self.model = DEFAULT_MODELS.get(self.provider, "")

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def has_credentials(self) -> bool:
        if self.provider in ("heuristic", "ollama"):
            return True
        env = API_KEY_ENV.get(self.provider)
        return bool(env and os.getenv(env))


def get_settings(**overrides) -> Settings:
    s = Settings()
    for k, v in overrides.items():
        if v is not None and hasattr(s, k):
            setattr(s, k, v)
    if "provider" in overrides and "model" not in overrides:
        s.model = os.getenv("LLM_MODEL", "") if s.provider == os.getenv("LLM_PROVIDER", "groq") else ""
        s.model = s.model or DEFAULT_MODELS.get(s.provider, "")
    return s
