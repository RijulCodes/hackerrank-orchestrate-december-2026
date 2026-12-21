"""Token usage and cost report for the run that produced output.csv.

Reads code/runs/<run>/usage.jsonl (one line per model call, written by
agent/llm.py) and writes code/evaluation/usage_report.md.

Usage (from the repository root):
    python code/evaluation/usage_report.py            # scored run
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402
from agent.data import read_request_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scored")
    ap.add_argument("--requests", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "usage_report.md")
    ap.add_argument("--billed-usd", type=float, default=0.0,
                    help="Actual amount billed for this run (0 for a free-tier project).")
    args = ap.parse_args()
    run_dir = config.RUNS_DIR / args.run
    req_file = args.requests or (config.SCORED_REQUESTS if args.run == "scored" else config.SAMPLE_REQUESTS)
    n_requests = len(read_request_file(req_file))
    calls = [json.loads(l) for l in (run_dir / "usage.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    keys = ("prompt_tokens", "cached_tokens", "output_tokens", "thinking_tokens", "cost_usd")
    by_model: dict[str, dict] = defaultdict(lambda: {"calls": 0, **{k: 0 for k in keys}})
    by_purpose: dict[tuple, dict] = defaultdict(lambda: {"calls": 0, **{k: 0 for k in keys}})
    for c in calls:
        for agg in (by_model[c["model"]], by_purpose[(c["model"], c["purpose"])]):
            agg["calls"] += 1
            for k in keys:
                agg[k] += c[k]
    tot = {"calls": len(calls), **{k: sum(c[k] for c in calls) for k in keys}}
    total_tokens = tot["prompt_tokens"] + tot["output_tokens"] + tot["thinking_tokens"]
    cases_with_calls = len({c["case_id"] for c in calls if c["case_id"]})
    media_cache = list(config.MEDIA_CACHE_DIR.glob("*.json"))
    case_models: dict[str, int] = defaultdict(int)
    for f in (run_dir / "cases").glob("*.json"):
        ck = json.loads(f.read_text(encoding="utf-8"))
        case_models[f"{ck.get('model')} ({ck.get('status')})"] += 1

    def row(name, a):
        tt = a["prompt_tokens"] + a["output_tokens"] + a["thinking_tokens"]
        return (f"| {name} | {a['calls']:,} | {a['prompt_tokens']:,} | {a['cached_tokens']:,} | {a['output_tokens']:,} | "
                f"{a['thinking_tokens']:,} | {tt:,} | ${a['cost_usd']:.4f} |")

    head = "| | calls | input tokens | of which cached | output tokens | thinking tokens | total tokens | est. cost at list price |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [
        "# Token usage and cost report",
        "",
        f"Run: `code/runs/{args.run}` — the full-dataset run that produced the submitted `output.csv` "
        f"({n_requests} requests; resumed runs append to the same log). Source: `code/runs/{args.run}/usage.jsonl`, one line per model call.",
        "",
        "## Providers and models",
        "",
        "- Provider: Google Gemini API (Google AI Studio key), Python SDK `google-genai`.",
        f"- Agent (tool-calling reasoning): `{config.agent_model()}` (thinking level LOW).",
        f"- Creative inspection (images/videos, cached per media file): `{config.media_model()}`.",
        "",
        "## Totals by model",
        "",
        head, sep,
        *[row(f"`{m}`", a) for m, a in sorted(by_model.items())],
        row("**All models**", tot),
        "",
        "## Breakdown by purpose",
        "",
        head, sep,
        *[row(f"`{m}` / {p}", a) for (m, p), a in sorted(by_purpose.items())],
        "",
        "## Per request",
        "",
        f"- Requests in the run: {n_requests} (cases with at least one model call: {cases_with_calls}).",
        "- Cases by agent model (from checkpoints): " + ", ".join(
            f"`{m}` {n}" for m, n in sorted(case_models.items())) + ".",
        f"- Model calls: {tot['calls']:,} total, {tot['calls'] / n_requests:.2f} per request.",
        f"- Tokens: {total_tokens:,} total (input {tot['prompt_tokens']:,}, output {tot['output_tokens']:,}, thinking "
        f"{tot['thinking_tokens']:,}); {total_tokens / n_requests:,.0f} per request on average.",
        f"- Estimated cost at Standard list prices: ${tot['cost_usd']:.4f} total, ${tot['cost_usd'] / n_requests:.5f} per request.",
        f"- **Actual amount billed: ${args.billed_usd:.2f}.** The project ran on the Gemini API free tier (no billing account linked); "
        "the estimate shows what the same run would cost on the paid Standard tier.",
        "",
        "## How cost is estimated",
        "",
        "- cost = (input − cached) × input price + cached × cached-input price + (output + thinking) × output price, per 1M tokens.",
        "- List prices used (USD per 1M tokens, ai.google.dev pricing page read 2026-12-13): "
        + "; ".join(f"`{m}` in ${p['input']}, cached ${p['cached']}, out ${p['output']}" for m, p in config.PRICES.items()
                    if m in by_model) + ".",
        "- Models with no list price recorded (" + (", ".join(f"`{m}`" for m in by_model if m not in config.PRICES) or "none")
        + ") show $0: Gemma models on the Gemini API are offered on the free tier only.",
        f"- Media descriptions are cached on disk ({len(media_cache)} files in `code/cache/media/`) and reused across cases; "
        "a few were created during the pilot runs before this run, so their one-time cost is not in this log.",
        "- Not included: development/pilot runs and the evaluator (which makes no model calls).",
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}: {tot['calls']} calls, est. ${tot['cost_usd']:.4f}")


if __name__ == "__main__":
    main()
