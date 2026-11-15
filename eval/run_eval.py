"""CLI: run the evaluation.

Examples
  python -m eval.run_eval --variants B0,FW                      # offline, no API key needed
  python -m eval.run_eval --variants B1,B2,B3,B4,B5 --limit 12 --sleep 4   # LLM variants (free-tier friendly)
  python -m eval.run_eval --variants B5 --tags robustness
"""
from __future__ import annotations

import argparse
import warnings

from agent.config import get_settings
from eval.harness import load_cases, run_eval

warnings.filterwarnings("ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="B0,FW", help="comma list of B0,B1,B2,FW,B3,B4,B5,B5U")
    ap.add_argument("--provider", default=None, help="override LLM_PROVIDER (groq, google_genai, anthropic, openai, ollama)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases")
    ap.add_argument("--tags", default=None, help="comma list of clean,memory,misleading_memory,robustness")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between LLM cases (rate limits)")
    a = ap.parse_args()
    settings = get_settings(provider=a.provider, model=a.model)
    cases = load_cases(a.tags.split(",") if a.tags else None, a.limit)
    out = run_eval([v.strip() for v in a.variants.split(",")], settings, cases, a.sleep,
                   progress=lambda msg, k, n: print(f"[{k}/{n}] {msg}", flush=True))
    print("\nResults written to", out)
    print((out / "report.md").read_text(encoding="utf-8")[:4000])


if __name__ == "__main__":
    main()
