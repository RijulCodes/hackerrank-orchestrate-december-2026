"""Central configuration: paths, model names, prices.

Nothing secret lives here. The API key is read from the environment
(loaded from a .env file by `load_env()`), never hard-coded or logged.
"""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent          # .../code
REPO_ROOT = CODE_DIR.parent                                 # repository root
DATASET_DIR = Path(os.environ.get("DATASET_DIR", REPO_ROOT / "dataset"))
RUNS_DIR = CODE_DIR / "runs"
CACHE_DIR = CODE_DIR / "cache"
MEDIA_CACHE_DIR = CACHE_DIR / "media"
SPEND_LEDGER = Path(os.environ.get("SPEND_LEDGER", RUNS_DIR / "spend_ledger.jsonl"))  # all paid calls, across every run

SCORED_REQUESTS = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT = DATASET_DIR / "sample_output.csv"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

# USD per 1M tokens (Standard tier), from ai.google.dev pricing page, read 2026-12-13.
# Thinking tokens are billed as output. Cached input is billed at the cache rate.
PRICES = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cached": 0.075},
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75, "cached": 0.075},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50, "cached": 0.03},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50, "cached": 0.025},
    "gemini-4-hydrogen": {"input": 1.50, "output": 7.50, "cached": 0.075},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00, "cached": 0.20},
}


def load_env() -> None:
    """Load .env from the repo root or code/ without overriding real env vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # dotenv is optional if the key is already exported
        return
    for p in (REPO_ROOT / ".env", CODE_DIR / ".env"):
        if p.exists():
            load_dotenv(p, override=False)


def agent_model() -> str:
    return os.environ.get("AGENT_MODEL", "gemini-3.1-flash-lite")


def media_model() -> str:
    return os.environ.get("MEDIA_MODEL", "gemini-3.5-flash-lite")


def max_workers() -> int:
    return int(os.environ.get("MAX_WORKERS", "4"))


def spend_cap_usd() -> float:
    """Hard stop for estimated spend across all runs (USD). Default leaves margin under a $5 prepay."""
    return float(os.environ.get("SPEND_CAP_USD", "4.50"))


def spend_reserve_usd() -> float:
    """Headroom kept for calls already in flight on other workers."""
    return float(os.environ.get("SPEND_RESERVE_USD", "0.05"))


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Put it in a .env file at the repository root "
            "(see code/.env.example)."
        )
    return key
