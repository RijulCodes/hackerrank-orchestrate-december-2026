"""CSV writing and the safe fallback row for failed cases."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import config


def fallback_plan(req: dict, reason: str) -> dict:
    """A valid, honest row for a case the agent could not finish.

    No allocations are invented: the whole budget is held unallocated and the
    rationale says why, so the output always has one row per request.
    """
    budget = req["budget_usd"]
    b = int(budget) if float(budget) == int(budget) else round(budget, 2)
    return {
        "allocations": [],
        "unallocated_budget_usd": b,
        "decision_metrics": [],
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [{"source_id": req["case_id"], "detail": f"Request budget ${b} and {req['secondary_metric']} "
                                                                  f"{req['secondary_operator']} {req['secondary_limit_pct']}%; no validated plan was produced."}],
        "rationale": (f"Not analysed: {reason.rstrip('.')}; budget held. No validated plan was produced, so the full ${b} "
                      f"is held unallocated rather than committed without checked evidence. Rerun the case to produce a "
                      f"supported allocation."),
        "fallback_reason": reason[:500],
    }


def _j(v) -> str:
    return json.dumps(v if v is not None else [], ensure_ascii=False, separators=(",", ":"))


def plan_to_row(case_id: str, plan: dict) -> dict:
    return {
        "case_id": case_id,
        "allocations_json": _j(plan.get("allocations")),
        "unallocated_budget_usd": plan.get("unallocated_budget_usd"),
        "decision_metrics_json": _j(plan.get("decision_metrics")),
        "creative_recommendations_json": _j(plan.get("creative_recommendations")),
        "comparisons_json": _j(plan.get("comparisons")),
        "evidence_refs_json": _j(plan.get("evidence_refs")),
        "rationale": " ".join((plan.get("rationale") or "").split()),  # single line
    }


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=config.OUTPUT_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
