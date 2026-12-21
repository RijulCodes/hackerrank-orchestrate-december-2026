"""Thin Gemini wrapper: one shared client, retries, and per-call usage/cost tracking.

Every model call goes through `generate()`, which records prompt, cached,
output and thinking tokens plus an estimated cost into a UsageTracker. The
tracker appends one JSON line per call to the run's usage.jsonl, which the
usage report is built from. The API key is never written anywhere.
"""
from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from . import config

_client: genai.Client | None = None
_client_lock = threading.Lock()


def client() -> genai.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = genai.Client(
                api_key=config.api_key(),
                http_options=types.HttpOptions(timeout=180_000),  # ms
            )
    return _client


def estimate_cost(model: str, prompt: int, cached: int, output: int) -> float:
    p = config.PRICES.get(model)
    if not p:
        return 0.0
    uncached = max(prompt - cached, 0)
    return (uncached * p["input"] + cached * p["cached"] + output * p["output"]) / 1_000_000


class SpendLedger:
    """Running total of estimated spend across ALL runs (code/runs/spend_ledger.jsonl).

    `check()` is called before every model call and raises BudgetExhausted when
    spent + reserve would exceed SPEND_CAP_USD, so a run stops *before* the cap.
    The reserve covers calls already in flight on other worker threads.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.total = 0.0
        self.calls = 0
        self.max_call = 0.0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = json.loads(line).get("cost_usd", 0.0)
                    self.total += c
                    self.calls += 1
                    self.max_call = max(self.max_call, c)

    def check(self, purpose: str) -> None:
        cap = config.spend_cap_usd()
        with self.lock:
            # headroom = in-flight reserve + the most expensive single call seen so far
            reserve = config.spend_reserve_usd() + self.max_call
            if self.total + reserve > cap:
                raise BudgetExhausted(
                    f"Spend cap reached: ${self.total:.4f} spent of ${cap:.2f} cap (reserve ${reserve:.2f}). "
                    f"Stopping before '{purpose}'. Raise SPEND_CAP_USD only if you have budget left.")

    def add(self, rec: dict) -> None:
        with self.lock:
            self.total += rec["cost_usd"]
            self.calls += 1
            self.max_call = max(self.max_call, rec["cost_usd"])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")


_ledger: SpendLedger | None = None
_ledger_lock = threading.Lock()


def ledger() -> SpendLedger:
    global _ledger
    with _ledger_lock:
        if _ledger is None:
            _ledger = SpendLedger(config.SPEND_LEDGER)
    return _ledger


class UsageTracker:
    """Thread-safe usage log. One instance per run."""

    def __init__(self, path: Path | None):
        self.path = path
        self.lock = threading.Lock()
        self.case_cost: dict[str, float] = {}
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, *, case_id: str | None, purpose: str, model: str, usage, latency_s: float, ok: bool = True):
        prompt = getattr(usage, "prompt_token_count", None) or 0
        cached = getattr(usage, "cached_content_token_count", None) or 0
        cand = getattr(usage, "candidates_token_count", None) or 0
        thoughts = getattr(usage, "thoughts_token_count", None) or 0
        tool_prompt = getattr(usage, "tool_use_prompt_token_count", None) or 0
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "case_id": case_id, "purpose": purpose, "model": model, "ok": ok,
            "prompt_tokens": prompt + tool_prompt, "cached_tokens": cached,
            "output_tokens": cand, "thinking_tokens": thoughts,
            "cost_usd": round(estimate_cost(model, prompt + tool_prompt, cached, cand + thoughts), 6),
            "latency_s": round(latency_s, 2),
        }
        with self.lock:
            if case_id:
                self.case_cost[case_id] = self.case_cost.get(case_id, 0.0) + rec["cost_usd"]
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
        return rec


_RETRY_CODES = {408, 429, 500, 502, 503, 504}
MAX_WAIT_S = 300  # waits longer than this are treated as "quota exhausted"


class QuotaExhausted(RuntimeError):
    """A quota that will not recover within this run (e.g. a per-day limit).

    Raised instead of retrying, so the runner can stop cleanly and leave the
    remaining cases unrun (they resume on the next run) rather than failing them.
    """


class BudgetExhausted(QuotaExhausted):
    """Our own spend cap (or an empty prepaid balance, HTTP 402) was reached."""


def _quota_info(e: errors.APIError) -> tuple[str, float | None]:
    """(quota ids joined, retry delay seconds) from a 429 error body."""
    body = getattr(e, "details", None) or getattr(e, "response_json", None) or {}
    err = body.get("error", body) if isinstance(body, dict) else {}
    ids, delay = [], None
    for d in err.get("details", []) if isinstance(err, dict) else []:
        for v in d.get("violations", []) or []:
            ids.append(str(v.get("quotaId", "")))
        if "retryDelay" in d:
            try:
                delay = float(str(d["retryDelay"]).rstrip("s"))
            except ValueError:
                pass
    return ",".join(ids), delay


def generate(*, model: str, contents, cfg: types.GenerateContentConfig, tracker: UsageTracker | None,
             case_id: str | None, purpose: str, max_attempts: int = 6):
    """Call Gemini with backoff on rate-limit / server errors.

    Per-minute 429s wait for the server's retryDelay; per-day (or very long)
    quota errors raise QuotaExhausted immediately.
    """
    delay = 4.0
    led = ledger()
    for attempt in range(1, max_attempts + 1):
        led.check(purpose)  # stop BEFORE a call that could cross the cap
        t0 = time.time()
        try:
            resp = client().models.generate_content(model=model, contents=contents, config=cfg)
            rec = (tracker or UsageTracker(None)).record(case_id=case_id, purpose=purpose, model=model,
                                                         usage=resp.usage_metadata, latency_s=time.time() - t0)
            led.add(rec)
            return resp
        except errors.APIError as e:
            code = getattr(e, "code", None)
            if code == 402:
                raise BudgetExhausted("Gemini returned 402: the prepaid credit balance is empty.") from e
            wait = delay + random.uniform(0, delay / 2)
            if code == 429:
                quota_ids, server_delay = _quota_info(e)
                if "PerDay" in quota_ids or (server_delay or 0) > MAX_WAIT_S:
                    raise QuotaExhausted(
                        f"Gemini quota exhausted for {model} ({quota_ids or 'unknown quota'}; "
                        f"retry in ~{int(server_delay or 0)}s). Enable billing / raise the tier, or wait.") from e
                if server_delay:
                    wait = server_delay + random.uniform(0, 3)
            if code in _RETRY_CODES and attempt < max_attempts:
                time.sleep(wait)
                delay = min(delay * 2, 90)
                continue
            raise
        except Exception as e:  # network hiccups (httpx timeouts etc.)
            if attempt < max_attempts and "timeout" in type(e).__name__.lower() + str(e).lower():
                time.sleep(delay)
                delay = min(delay * 2, 90)
                continue
            raise
