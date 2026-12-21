"""Evaluator for the campaign agent: one verdict per case, from evidence to decision.

It re-reads each case's trace and checkpoint (no model calls, so it is free and
deterministic) and checks three things:

  Evidence  - did the agent retrieve the case context and the records the
              question needs (A/B tests, creatives, video segments, peers)?
              Are all citations real, retrieved by the agent, and visible at as_of?
  Reasoning - do funded metrics match the Python recomputation from the cited
              records? Are relevant completed comparisons analyzed? Are proposed
              tests complete, and are test cost / budget figures consistent?
  Decision  - does the final plan pass the independent validator (budget,
              eligibility, scope caps, ad limits, settled-and-passing evidence)?
              Does unallocated_budget_usd reconcile?

Usage (from the repository root):
    python code/evaluation/main.py                       # scored run -> code/evaluation/evaluation.md
    python code/evaluation/main.py --run sample --expected dataset/sample_output.csv --out <file>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import config  # noqa: E402
from agent.data import CaseData, load_requests, read_request_file  # noqa: E402
from agent.tools import _ID_RE  # noqa: E402
from agent.validator import best_evidence, validate_plan  # noqa: E402

CREATIVE_WORDS = re.compile(r"\b(video|opening|open with|scene|shot|timestamp|image|still|photo|copy|wording|headline|"
                            r"line|sentence|caption|message|creative|frame|carousel|cta|playback|segment|cut)\b", re.I)
PEER_WORDS = re.compile(r"\b(peer|competitor|benchmark|borrow|similar compan)", re.I)
TEST_WORDS = re.compile(r"\b(test|experiment|comparison|a/b|arm)\b", re.I)
PRICE_WORDS = re.compile(r"\$\s?\d+[^.]{0,40}\b(per arm|each arm|arm)\b|\bfee\b", re.I)


def load_trace(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    # keep only the last attempt (a case may have been retried after a quota stop)
    starts = [i for i, r in enumerate(out) if r["kind"] == "start"]
    return out[starts[-1]:] if starts else out


def evaluate_case(case_id: str, run_dir: Path, expected: dict | None) -> dict:
    req = load_requests()[case_id]
    ck_path = run_dir / "cases" / f"{case_id}.json"
    if not ck_path.exists():
        return {"case_id": case_id, "verdict": "NOT_RUN", "reasons": ["Not analysed: API quota exhausted before this case ran; the code-generated fallback row holds the full budget with no allocations."], "steps": []}
    ck = json.loads(ck_path.read_text(encoding="utf-8"))
    plan = ck["plan"]
    trace = load_trace(run_dir / "traces" / f"{case_id}.jsonl")
    tool_calls = [r for r in trace if r["kind"] == "tool_call"]
    steps = [r["name"] for r in tool_calls]
    if ck["status"] != "ok":
        return {"case_id": case_id, "verdict": "FALLBACK", "steps": steps,
                "reasons": [f"Not analysed: the agent did not produce a validated plan ({(ck.get('error') or '')[:100]}); the code-generated fallback row holds the full budget with no allocations."]}

    case = CaseData(case_id)
    problems, notes = [], []

    # ---------- Evidence ----------
    retrieved = {case.case_id, case.campaign_id}
    retrieved_comparisons = set()
    for r in tool_calls:
        if r["name"] == "submit_plan":
            continue
        text = json.dumps(r["result"], ensure_ascii=False)
        retrieved |= {i for i in _ID_RE.findall(text) if i in case.visible_ids}
        retrieved |= set(re.findall(r"media/[^\s\"']+", text))
        if r["name"] == "get_ab_tests":
            retrieved_comparisons |= {c["comparison_id"] for c in r["result"].get("comparisons", [])}
    if "get_case_context" not in steps:
        problems.append("Evidence: never retrieved the case context (brief, scopes, limits).")
    q = req["question"]
    if case.ab_tests and TEST_WORDS.search(q) and "get_ab_tests" not in steps:
        notes.append("Evidence: question mentions a test/comparison and completed comparisons exist, but get_ab_tests was not called.")
    if CREATIVE_WORDS.search(q) and not ({"inspect_creative", "get_video_segments"} & set(steps)):
        notes.append("Evidence: question is about creative details but no creative/video inspection was made.")
    if PEER_WORDS.search(q) and case.peer_deliveries and "get_peer_benchmarks" not in steps and "inspect_creative" not in steps:
        notes.append("Evidence: question mentions peers but peer evidence was not retrieved.")

    # ---------- Decision (independent re-validation) ----------
    errors, warnings, _ = validate_plan(case, {**plan, "allocations": plan["allocations"]},
                                        retrieved=retrieved, retrieved_comparisons=retrieved_comparisons)
    problems += [f"Decision/validator: {e}" for e in errors]
    total = sum(a["allocation_usd"] for a in plan["allocations"])
    if abs((req["budget_usd"] - total) - float(plan["unallocated_budget_usd"])) > 0.01:
        problems.append(f"Decision: unallocated {plan['unallocated_budget_usd']} != budget {req['budget_usd']} - allocated {total}.")

    # ---------- Reasoning ----------
    for a in plan["allocations"]:
        ev = best_evidence(case, a["scope"]["scope_id"], a["ad_variant_id"])
        if ev and ev["qualifies"]:
            m = ev["metrics"]
            notes.append(f"Funded {a['ad_variant_id']}/{a['scope']['scope_id']} ${a['allocation_usd']}: "
                         f"{m['primary']['name']}={m['primary']['value']}, {m['secondary']['name']}={m['secondary']['value']}% "
                         f"(limit {req['secondary_operator']} {req['secondary_limit_pct']}%).")
    for c in plan["comparisons"]:
        if c.get("status") == "proposed":
            if not c.get("held_fixed") or not c.get("varied"):
                problems.append("Reasoning: proposed test lacks varied/held_fixed.")
            if "available_for_test_usd" in c:
                avail = round(req["budget_usd"] - total, 2)
                if abs(float(c["available_for_test_usd"] or 0) - avail) > 0.01:
                    problems.append(f"Reasoning: available_for_test_usd {c['available_for_test_usd']} != budget left after rollout {avail}.")
                if "estimated_cost_usd" in c and "fits_budget" in c and c["estimated_cost_usd"] is not None:
                    if bool(c["fits_budget"]) != (float(c["estimated_cost_usd"]) <= float(c["available_for_test_usd"] or 0) + 1e-9):
                        problems.append("Reasoning: fits_budget is inconsistent with estimated_cost_usd and available_for_test_usd.")
            elif PRICE_WORDS.search(q):
                notes.append("Reasoning: question gives test prices but the proposed test has no cost/budget fields.")
    warn_soft = [w for w in warnings if not w.startswith("Unused room")]
    notes += [f"Validator warning: {w}" for w in warn_soft[:3]]

    # ---------- vs expected (sample runs only) ----------
    if expected and case_id in expected:
        e = expected[case_id]
        ea = sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in json.loads(e["allocations_json"]))
        ga = sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in plan["allocations"])
        if ga == ea:
            notes.append("Matches the worked allocation exactly.")
        else:
            problems.append(f"Differs from worked allocation: expected {ea}, got {ga}.")

    if any(p.startswith(("Decision", "Evidence: never")) for p in problems):
        verdict = "FAIL"
    elif problems:
        verdict = "REVIEW"
    elif any(n.startswith(("Evidence:", "Reasoning:", "Validator warning")) for n in notes):
        verdict = "PASS_WITH_NOTES"
    else:
        verdict = "PASS"
    return {"case_id": case_id, "verdict": verdict, "reasons": problems + notes, "steps": steps,
            "turns": ck.get("turns"), "allocated": total, "unallocated": plan["unallocated_budget_usd"]}


def check_output_csv(path: Path, case_ids: list[str]) -> list[str]:
    issues = []
    raw = path.read_bytes()
    if b"\r\n" in raw:
        issues.append("CSV uses CRLF line endings (expected LF).")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        issues.append("CSV is not valid UTF-8.")
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    if header != config.OUTPUT_COLUMNS:
        issues.append(f"Header mismatch: {header}")
    ids = [row[0] for row in rows]
    if len(rows) != len(case_ids):
        issues.append(f"{len(rows)} data rows, expected {len(case_ids)}.")
    if sorted(ids) != sorted(case_ids):
        issues.append(f"case_id coverage mismatch: missing {sorted(set(case_ids) - set(ids))[:5]}, extra {sorted(set(ids) - set(case_ids))[:5]}.")
    for row in rows:
        d = dict(zip(header, row))
        for col in header:
            if col.endswith("_json"):
                try:
                    v = json.loads(d[col])
                    if not isinstance(v, list) or any(not isinstance(x, dict) for x in v):
                        issues.append(f"{d['case_id']}: {col} is not an array of objects.")
                    if "\n" in d[col]:
                        issues.append(f"{d['case_id']}: {col} is not single-line.")
                except json.JSONDecodeError:
                    issues.append(f"{d['case_id']}: {col} is not valid JSON.")
        try:
            float(d["unallocated_budget_usd"])
        except ValueError:
            issues.append(f"{d['case_id']}: unallocated_budget_usd is not a number.")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scored")
    ap.add_argument("--requests", type=Path, default=None)
    ap.add_argument("--output-csv", type=Path, default=None)
    ap.add_argument("--expected", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "evaluation.md")
    args = ap.parse_args()
    run_dir = config.RUNS_DIR / args.run
    req_file = args.requests or (config.SCORED_REQUESTS if args.run == "scored" else config.SAMPLE_REQUESTS)
    out_csv = args.output_csv or (config.REPO_ROOT / "output.csv" if args.run == "scored" else run_dir / "output.csv")
    ids = read_request_file(req_file)
    if args.run != "scored":
        ids = [i for i in ids if (run_dir / "cases" / f"{i}.json").exists()]
    expected = None
    if args.expected:
        with open(args.expected, encoding="utf-8", newline="") as f:
            expected = {r["case_id"]: r for r in csv.DictReader(f)}

    results = [evaluate_case(cid, run_dir, expected) for cid in ids]
    counts = Counter(r["verdict"] for r in results)
    csv_issues = check_output_csv(out_csv, ids) if out_csv.exists() else [f"{out_csv} not found."]

    lines = [
        "# Evaluation report",
        "",
        f"Run: `code/runs/{args.run}`, requests: `{req_file.name}`, output: `{out_csv.name}`. Generated by `code/evaluation/main.py` "
        "(deterministic: re-reads traces and checkpoints and recomputes every check from the dataset; no model calls).",
        "",
        "## How cases are judged",
        "",
        "- **Evidence**: case context retrieved; A/B tests, creative/video and peer evidence retrieved when the question needs them; "
        "every citation is a real record that the agent's own tool calls returned and that was published by `as_of`.",
        "- **Reasoning**: funded metrics match the Python recomputation; relevant completed comparisons are analyzed; proposed tests "
        "state what varies and what is held fixed; test cost, budget-after-rollout and `fits_budget` are consistent.",
        "- **Decision**: the plan independently passes the validator (budget, eligible scopes, scope caps, ad limits in force, "
        "settled primary and passing secondary for every funded ad) and `unallocated_budget_usd` reconciles.",
        "- Verdicts: **PASS** (no issues), **PASS_WITH_NOTES** (decision valid; minor evidence/reasoning notes), **REVIEW** "
        "(a reasoning inconsistency), **FAIL** (a decision constraint is broken), **FALLBACK** (not analysed: case started but no validated plan; budget held), "
        "**NOT_RUN** (not analysed: quota exhausted before the case ran; budget held).",
        "",
        "## Summary",
        "",
        f"- Cases: {len(results)}",
        *[f"- {k}: {v}" for k, v in sorted(counts.items())],
        f"- Output CSV contract check: {'OK' if not csv_issues else 'ISSUES'}",
        *[f"  - {i}" for i in csv_issues[:20]],
        "",
        "## Verdict per case",
        "",
        "| case_id | verdict | allocated / unallocated | steps (tool calls in order) | reasons |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        reasons = "; ".join(r.get("reasons", [])) or "All checks passed."
        reasons = reasons.replace("|", "/").replace("\n", " ")
        alloc = f"{r.get('allocated', '')} / {r.get('unallocated', '')}" if "allocated" in r else ""
        lines.append(f"| {r['case_id']} | {r['verdict']} | {alloc} | {' → '.join(r.get('steps', []))} | {reasons} |")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out} : {dict(counts)} ; CSV issues: {len(csv_issues)}")


if __name__ == "__main__":
    main()
