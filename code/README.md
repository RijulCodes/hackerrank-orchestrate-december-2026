# Campaign budget agent — HackerRank Orchestrate, December 2026

A Gemini tool-calling agent that decides, for each client request, which ads to fund, in which scopes, and how much,
and supports the plan with metrics, creative recommendations, A/B findings or test proposals, and citations.
**Gemini makes the decisions and chooses which tools to call; Python retrieves the evidence (cut off at `as_of`), does
all arithmetic, and validates the final plan.**

## Setup

Requires Python 3.11+ (developed on 3.13). The contents of `code.zip` belong in a `code/` folder at the challenge
repository root, next to `dataset/`. All commands below run from the repository root.

```bash
pip install -r code/requirements.txt
cp code/.env.example .env        # then put your key in .env: GEMINI_API_KEY=...
```

The key is read from `.env` (repository root or `code/`) and is never printed or logged. `.env` is git-ignored.
The dataset is expected at `dataset/` (override with `DATASET_DIR`).

## Reproduce `output.csv` (one command)

```bash
python code/main.py
```

This runs all 500 requests in `dataset/marketing_requests.csv` and writes `output.csv` at the repository root.
Then build the reports:

```bash
python code/evaluation/main.py          # -> code/evaluation/evaluation.md (one verdict per case)
python code/evaluation/usage_report.py  # -> code/evaluation/usage_report.md (calls, tokens, cost)
```

Useful options: `--sample` (use the 37 sample requests), `--cases case_01,case_02`, `--workers N`, `--run-name X`,
`--assemble-only` (rebuild the CSV from checkpoints). The run used for the submission:
`SPEND_LEDGER=code/runs/scored/free_tier_ledger.jsonl SPEND_CAP_USD=10 python code/main.py --workers 4`.

**Resumable.** Each finished case is checkpointed to `code/runs/<run>/cases/<case_id>.json` (atomic write). Re-running
the same command skips finished cases and retries failed ones. If the API quota or the spend cap is reached, the run
stops cleanly *without* marking the remaining cases, so the next run continues from there.

**Always 500 rows.** A case the agent cannot finish gets a safe row: no allocations, the whole budget unallocated, and
a rationale saying no validated plan was produced. Nothing is invented.

## How it works

```
request ──► Gemini (system prompt + 13 tool declarations)
              │  decides which tools to call, in parallel batches
              ▼
           Python tools  ── data.py: every query filtered to as_of
              │              calc.py: exact metrics and arithmetic
              │              media.py: Gemini vision on the real image/video (cached)
              ▼
           submit_plan ──► validator.py: hard errors → back to Gemini to fix
                                          warnings  → Gemini revises or acknowledges
                                          accepted  → checkpoint → output.csv row
```

| File | Role |
| --- | --- |
| `agent/data.py` | Loads the 8 SQLite tables read-only. `CaseData` exposes only records visible at `as_of`: deliveries run by the cutoff, the latest report snapshot published by the cutoff (`null` + `settles_on` = **pending**), and the ad limit **in force** (superseded and not-yet-effective limits are listed separately). |
| `agent/calc.py` | `compute_metrics`: pools chosen deliveries and computes the primary metric for the request's objective — `cost_per_outcome` (spend ÷ qualifying outcomes), `max_confirmed_outcomes` (count, plus outcomes per $100), `net_value` (outcomes × (value − incentive) − spend, plus net per dollar) — and the secondary rate with an inclusive `<=`/`>=` limit check. `calculate`: safe arithmetic. |
| `agent/tools.py` | The tools Gemini can call: `get_case_context` (brief, scopes, ads, limits, candidate metrics with report IDs), `get_deliveries`, `get_outcome_reports`, `get_secondary_reports`, `compute_metrics`, `calculate`, `get_ab_tests`, `get_video_segments`, `inspect_creative`, `get_peer_benchmarks`, `list_ads`, `submit_plan`. It records which record IDs each result returned. |
| `agent/validator.py` | Rejects plans that break budget, eligibility, scope caps or ad limits, fund an ad whose evidence in that scope is pending or fails the secondary limit, cite records that are post-cutoff, nonexistent or never retrieved, lack metrics for a funded ad, or have malformed JSON fields. Warns about unused room for a qualifying ad, a better unfunded ad, uncited backing reports, mismatched metric values, or an unanalysed relevant A/B test. Computes `unallocated_budget_usd` itself. |
| `agent/media.py` | Sends the actual JPG/MP4 (carousels: all images) to Gemini once per file and caches a structured description: timeline with mm:ss, verbatim on-screen text, people, objects, offers, names/places. |
| `agent/prompts.py` | System prompt: workflow and decision rules from the problem statement, plus field-format examples. No case-specific answers. |
| `agent/runner.py` | The agent loop for one case, JSONL traces, checkpoints, a turn/cost wrap-up nudge, and a hard turn limit. |
| `agent/llm.py` | Gemini client, retries (waits for the server's `retryDelay` on per-minute 429s; stops on daily quota), per-call usage/cost log, and a cross-run spend ledger with a hard cap (`SPEND_CAP_USD`). |
| `main.py` | Parallel runner (thread pool), resume, CSV assembly in request order. |
| `evaluation/main.py` | The evaluator (below). |
| `evaluation/usage_report.py` | Token and cost report. |

### How the agent uses comparisons

- `get_case_context` lists the completed comparisons (`ab_tests.sqlite`) that touch this case's deliveries and were reported
  by `as_of`. `get_ab_tests` returns each arm's assigned deliveries, the changed element, what was held fixed, and
  Python-computed per-arm primary and secondary metrics.
- The agent reports an `analyzed` entry with both arms' results, says which arm met the secondary limit, and credits a
  specific element only when the comparison isolates it. The validator warns if a relevant completed comparison (one the
  agent retrieved, or one involving a funded ad) is not analysed.
- When more evidence would change the decision, the agent proposes a test (`status: proposed`, `comparison_id: null`)
  with arms, what varies, what is held fixed, and a decision rule on the primary and secondary metric. When the request
  gives test prices, it adds `estimated_cost_usd`, `available_for_test_usd` (budget minus rollout) and `fits_budget`.
  Proposed tests never change today's allocation.
- Video segment metrics and the inspected creative give the timestamps, image details or verbatim copy behind
  creative recommendations.

### How the evaluator reviews decisions

`python code/evaluation/main.py` re-reads every case's trace and checkpoint and recomputes the checks from the dataset.
It makes no model calls, so it is deterministic and free.

- **Evidence**: was the case context retrieved, and were A/B, creative/video and peer tools used when the question needs
  them? Is every citation a real record, returned by the agent's own tool calls, and published by `as_of`?
- **Reasoning**: do funded metrics match the recomputation? Are relevant comparisons analysed? Are proposed tests
  complete, and are cost, budget-after-rollout and `fits_budget` consistent?
- **Decision**: the plan is re-validated independently (budget, eligibility, caps, ad limits, settled and passing
  evidence), and `unallocated_budget_usd` must reconcile.
- It also checks `output.csv` against the contract: header, 500 unique case IDs, JSON arrays of objects on one line,
  UTF-8, LF. With `--expected dataset/sample_output.csv` it also compares allocations with the worked sample plans.

Verdicts: PASS, PASS_WITH_NOTES, REVIEW, FAIL, FALLBACK, NOT_RUN — one per scored `case_id` in `evaluation/evaluation.md`.

## Models, cost and nondeterminism

- Agent: `gemini-3.1-flash-lite` (thinking LOW). Media: `gemini-3.5-flash-lite`, video sampled at 1 fps.
  Override with `AGENT_MODEL` / `MEDIA_MODEL`.
- Measured during development: about 3–5 agent turns and about $0.01 per case at Standard list prices. The submitted run
  used the free tier, so the amount billed was $0; `evaluation/usage_report.md` gives exact counts and the list-price
  estimate.
- Cost controls: the case context (`get_case_context`) is fetched locally and sent with the first message (`PREFETCH_CONTEXT=1`, the default; cases run before this was added called it as their first tool), parallel tool calls per turn, a wrap-up nudge after 6 turns or $0.03 per case,
  a 12-turn hard limit, media descriptions cached across cases, and a spend cap checked before every call. The cap
  allows for calls in flight, and an empty prepaid balance (HTTP 402) also stops the run.
- Free-tier quota and model mix in the submitted run: each free model allows about 500 requests per day, and a case needs
  about 5–6 calls. The submitted run therefore resumed from checkpoints several times, switching the agent among free
  models (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, briefly `gemini-3.6-flash` and `gemini-4-hydrogen`) as each daily quota ran out. A second process ran `gemma-4-31b-it` (free, tool calling, no thinking-level setting) on the tail of the request list at the same time. On sample case_01 it reproduced the worked allocation exactly. `gemma-4-26b-a4b-it` also ran on a share of those cases. Gemma's free tier caps input at 16,000 tokens per minute, so a case whose conversation grows past that cannot finish. Those cases keep the safe held-budget row (verdict FALLBACK in `evaluation/evaluation.md`).
  Each checkpoint records the model that produced that case, and `evaluation/usage_report.md` gives counts per model.
  Every model ran the same prompt, tools and validator. To reproduce with one model, set `AGENT_MODEL` and run on a
  paid tier.
- Nondeterminism: Gemini sampling (default temperature) and provider-side model updates mean a rerun can differ in
  wording and occasionally in decisions. All numbers come from Python, and every plan must pass the same validator,
  so budget, eligibility and limit rules hold on every run. Media descriptions are cached, so creative facts stay stable
  across reruns once generated.

## Repository layout produced by a run

```
code/runs/<run>/cases/*.json      checkpoints (status, plan, turns, tools used, est. cost)
code/runs/<run>/traces/*.jsonl    scored agent traces: every model turn and tool call with results
code/runs/<run>/usage.jsonl       one line per model call (tokens, est. cost, latency)
code/cache/media/*.json           cached creative descriptions
```
