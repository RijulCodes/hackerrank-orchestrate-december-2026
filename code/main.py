"""Campaign budget agent: run requests and write output.csv.

Examples (from the repository root):
    python code/main.py                                   # all 500 scored requests -> ./output.csv
    python code/main.py --sample --cases case_01,case_02  # a few sample cases
    python code/main.py --sample                          # all 37 sample cases -> code/runs/sample/output.csv

Runs are resumable: every finished case is checkpointed in code/runs/<run>/cases/.
Re-running the same command skips finished cases and retries failed ones.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import config  # noqa: E402
from agent.data import CaseData, load_requests, read_request_file  # noqa: E402
from agent.llm import QuotaExhausted, UsageTracker, ledger  # noqa: E402
from agent.output import fallback_plan, plan_to_row, write_csv  # noqa: E402
from agent.runner import load_checkpoint, run_case, save_checkpoint  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true", help="Use dataset/sample_marketing_requests.csv")
    ap.add_argument("--requests", type=Path, help="Request CSV (default: scored marketing_requests.csv)")
    ap.add_argument("--cases", help="Comma-separated case IDs to run (default: all in the file)")
    ap.add_argument("--limit", type=int, help="Only the first N cases")
    ap.add_argument("--run-name", help="Checkpoint folder under code/runs/ (default: scored or sample)")
    ap.add_argument("--output", type=Path, help="Output CSV path")
    ap.add_argument("--workers", type=int, default=None, help="Parallel cases (default MAX_WORKERS env or 4)")
    ap.add_argument("--model", help="Agent model override")
    ap.add_argument("--no-retry-failed", action="store_true", help="Keep failed checkpoints instead of retrying them")
    ap.add_argument("--assemble-only", action="store_true", help="Only rebuild the CSV from checkpoints")
    return ap.parse_args()


def main():
    args = parse_args()
    config.load_env()
    req_file = args.requests or (config.SAMPLE_REQUESTS if args.sample else config.SCORED_REQUESTS)
    run_name = args.run_name or ("sample" if args.sample else "scored")
    run_dir = config.RUNS_DIR / run_name
    out_path = args.output or (config.REPO_ROOT / "output.csv" if run_name == "scored" else run_dir / "output.csv")
    all_ids = read_request_file(req_file)
    ids = [c.strip() for c in args.cases.split(",")] if args.cases else all_ids
    if args.limit:
        ids = ids[: args.limit]
    reqs = load_requests()

    todo = []
    for cid in ids:
        ck = load_checkpoint(run_dir, cid)
        if ck and (ck["status"] == "ok" or args.no_retry_failed):
            continue
        todo.append(cid)

    print(f"Run '{run_name}': {len(ids)} selected, {len(ids) - len(todo)} already checkpointed, {len(todo)} to run.")
    if todo and not args.assemble_only:
        config.api_key()  # fail fast if the key is missing (value is never printed)
        led = ledger()
        print(f"Spend ledger: ${led.total:.4f} estimated across {led.calls} paid calls; cap ${config.spend_cap_usd():.2f}. "
              f"Models: agent={args.model or config.agent_model()}, media={config.media_model()}.")
        tracker = UsageTracker(run_dir / "usage.jsonl")
        workers = args.workers or config.max_workers()
        t0 = time.time()
        done = 0
        quota_stop = None
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futs = {pool.submit(run_case, cid, run_dir, tracker, args.model): cid for cid in todo}
            for fut in as_completed(futs):
                cid = futs[fut]
                if fut.cancelled():
                    continue  # never started (run stopping): no checkpoint, so it resumes next run
                try:
                    res = fut.result()
                except QuotaExhausted as e:
                    # Leave this and all unstarted cases without a checkpoint; they resume next run.
                    if quota_stop is None:
                        quota_stop = str(e)
                        print(f"QUOTA EXHAUSTED at {cid}: {e}\nStopping: no new cases will start.", flush=True)
                        for f in futs:
                            f.cancel()
                    continue
                except Exception as e:  # should not happen: run_case catches its own errors
                    res = {"case_id": cid, "status": "failed", "error": repr(e), "plan": fallback_plan(reqs[cid], repr(e))}
                save_checkpoint(run_dir, res)
                done += 1
                alloc = res["plan"].get("allocations", [])
                print(f"[{done}/{len(todo)}] {cid}: {res['status']} turns={res.get('turns')} "
                      f"alloc={[(a['ad_variant_id'], a['scope']['scope_id'], a['allocation_usd']) for a in alloc]} "
                      f"unalloc={res['plan'].get('unallocated_budget_usd')} "
                      f"case=${res.get('est_cost_usd', 0):.4f} total=${ledger().total:.4f}/{config.spend_cap_usd():.2f}"
                      + (f" error={res['error'][:120]}" if res.get("error") else ""), flush=True)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        print(f"Finished {done} of {len(todo)} cases in {time.time() - t0:.0f}s with {workers} workers.")
        if quota_stop:
            print("Run stopped early because of the API quota. Re-run the same command to resume.")

    # Assemble the CSV in request-file order. Every request gets a row.
    rows, n_ok, n_fail, n_missing = [], 0, 0, 0
    for cid in all_ids if not args.cases and not args.limit else ids:
        ck = load_checkpoint(run_dir, cid)
        if ck is None:
            n_missing += 1
            plan = fallback_plan(reqs[cid], "API quota exhausted (free tier) before this case could run")
        elif ck["status"] != "ok":
            n_fail += 1
            err = ck.get("error") or ""
            why = ("API rate/quota limit (free tier) interrupted the case" if "429" in err or "RESOURCE_EXHAUSTED" in err
                   else "the agent did not produce a validated plan (" + err[:120] + ")")
            plan = fallback_plan(reqs[cid], why)
        else:
            plan = ck["plan"]
            n_ok += 1
        rows.append(plan_to_row(cid, plan))
    write_csv(rows, out_path)
    print(f"Wrote {len(rows)} rows to {out_path} (ok={n_ok}, failed->held={n_fail}, not run->held={n_missing}).")
    _print_usage(run_dir / "usage.jsonl")


def _print_usage(path: Path):
    if not path.exists():
        return
    calls = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not calls:
        return
    tot = lambda k: sum(c[k] for c in calls)  # noqa: E731
    print(f"Usage so far in this run folder: {len(calls)} calls, prompt={tot('prompt_tokens'):,} "
          f"(cached {tot('cached_tokens'):,}), output={tot('output_tokens'):,}, thinking={tot('thinking_tokens'):,}, "
          f"est. cost ${tot('cost_usd'):.4f}")


if __name__ == "__main__":
    main()
