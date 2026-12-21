# Token usage and cost report

Run: `code/runs/scored` — the full-dataset run that produced the submitted `output.csv` (500 requests; resumed runs append to the same log). Source: `code/runs/scored/usage.jsonl`, one line per model call.

## Providers and models

- Provider: Google Gemini API (Google AI Studio key), Python SDK `google-genai`.
- Agent (tool-calling reasoning): `gemini-3.1-flash-lite` (thinking level LOW).
- Creative inspection (images/videos, cached per media file): `gemini-3.5-flash-lite`.

## Totals by model

| | calls | input tokens | of which cached | output tokens | thinking tokens | total tokens | est. cost at list price |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.1-flash-lite` | 973 | 7,600,524 | 4,417,751 | 379,673 | 405,620 | 8,385,817 | $2.0841 |
| `gemini-3.5-flash-lite` | 983 | 5,989,369 | 2,990,012 | 326,373 | 47,277 | 6,363,019 | $1.9236 |
| `gemini-3.6-flash` | 38 | 257,587 | 47,393 | 7,534 | 10,667 | 275,788 | $0.2295 |
| `gemini-3.7-flash` | 1 | 6,237 | 4,138 | 135 | 0 | 6,372 | $0.0000 |
| `gemini-3.8-flash` | 6 | 39,155 | 4,128 | 860 | 0 | 40,015 | $0.0298 |
| `gemini-4-hydrogen` | 43 | 285,866 | 56,047 | 24,432 | 23,546 | 333,844 | $0.7088 |
| `gemma-4-26b-a4b-it` | 74 | 928,020 | 315,393 | 28,314 | 153,388 | 1,109,722 | $0.0000 |
| `gemma-4-31b-it` | 105 | 882,154 | 258,635 | 48,947 | 120,626 | 1,051,727 | $0.0000 |
| **All models** | 2,223 | 15,988,912 | 8,093,497 | 816,268 | 761,124 | 17,566,304 | $4.9757 |

## Breakdown by purpose

| | calls | input tokens | of which cached | output tokens | thinking tokens | total tokens | est. cost at list price |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.1-flash-lite` / agent_turn | 973 | 7,600,524 | 4,417,751 | 379,673 | 405,620 | 8,385,817 | $2.0841 |
| `gemini-3.5-flash-lite` / agent_turn | 762 | 5,626,400 | 2,990,012 | 270,130 | 47,277 | 5,943,807 | $1.6741 |
| `gemini-3.5-flash-lite` / media_describe | 66 | 118,662 | 0 | 38,264 | 0 | 156,926 | $0.1313 |
| `gemini-3.5-flash-lite` / media_question | 155 | 244,307 | 0 | 17,979 | 0 | 262,286 | $0.1182 |
| `gemini-3.6-flash` / agent_turn | 33 | 251,491 | 47,393 | 6,023 | 10,667 | 268,181 | $0.2192 |
| `gemini-3.6-flash` / media_describe | 1 | 1,434 | 0 | 310 | 0 | 1,744 | $0.0022 |
| `gemini-3.6-flash` / media_question | 4 | 4,662 | 0 | 1,201 | 0 | 5,863 | $0.0080 |
| `gemini-3.7-flash` / agent_turn | 1 | 6,237 | 4,138 | 135 | 0 | 6,372 | $0.0000 |
| `gemini-3.8-flash` / agent_turn | 5 | 37,995 | 4,128 | 564 | 0 | 38,559 | $0.0278 |
| `gemini-3.8-flash` / media_question | 1 | 1,160 | 0 | 296 | 0 | 1,456 | $0.0020 |
| `gemini-4-hydrogen` / agent_turn | 42 | 284,315 | 56,047 | 24,123 | 23,133 | 331,571 | $0.7010 |
| `gemini-4-hydrogen` / media_describe | 1 | 1,551 | 0 | 309 | 413 | 2,273 | $0.0077 |
| `gemma-4-26b-a4b-it` / agent_turn | 74 | 928,020 | 315,393 | 28,314 | 153,388 | 1,109,722 | $0.0000 |
| `gemma-4-31b-it` / agent_turn | 105 | 882,154 | 258,635 | 48,947 | 120,626 | 1,051,727 | $0.0000 |

## Per request

- Requests in the run: 500 (cases with at least one model call: 460).
- Cases by agent model (from checkpoints): `gemini-3.1-flash-lite (ok)` 215, `gemini-3.5-flash-lite (ok)` 168, `gemini-3.6-flash (ok)` 3, `gemini-4-hydrogen (ok)` 15, `gemma-4-26b-a4b-it (failed)` 3, `gemma-4-26b-a4b-it (ok)` 12, `gemma-4-31b-it (ok)` 42.
- Model calls: 2,223 total, 4.45 per request.
- Tokens: 17,566,304 total (input 15,988,912, output 816,268, thinking 761,124); 35,133 per request on average.
- Estimated cost at Standard list prices: $4.9757 total, $0.00995 per request.
- **Actual amount billed: $0.00.** The project ran on the Gemini API free tier (no billing account linked); the estimate shows what the same run would cost on the paid Standard tier.

## How cost is estimated

- cost = (input − cached) × input price + cached × cached-input price + (output + thinking) × output price, per 1M tokens.
- List prices used (USD per 1M tokens, ai.google.dev pricing page read 2026-12-13): `gemini-3.8-flash` in $0.75, cached $0.075, out $3.75; `gemini-3.6-flash` in $0.75, cached $0.075, out $3.75; `gemini-3.5-flash-lite` in $0.3, cached $0.03, out $2.5; `gemini-3.1-flash-lite` in $0.25, cached $0.025, out $1.5; `gemini-4-hydrogen` in $1.5, cached $0.075, out $7.5.
- Models with no list price recorded (`gemma-4-31b-it`, `gemma-4-26b-a4b-it`, `gemini-3.7-flash`) show $0: Gemma models on the Gemini API are offered on the free tier only.
- Media descriptions are cached on disk (235 files in `code/cache/media/`) and reused across cases; a few were created during the pilot runs before this run, so their one-time cost is not in this log.
- Not included: development/pilot runs and the evaluator (which makes no model calls).
