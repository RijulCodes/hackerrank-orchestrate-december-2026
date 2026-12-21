"""Deterministic calculators exposed to the agent as tools.

The LLM decides WHICH records to combine (which deliveries, which event, which
value per outcome); these functions only do the arithmetic, so the numbers in a
plan are reproducible and auditable.
"""
from __future__ import annotations

import ast
import math
import operator as op

from .data import CaseData


def compare(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    raise ValueError(f"Unknown operator {operator}")


def _combine_status(statuses: list[str]) -> str:
    if not statuses:
        return "unavailable"
    if "unavailable" in statuses:
        return "unavailable"
    if "pending" in statuses:
        return "pending"
    return "confirmed"


def compute_metrics(
    case: CaseData,
    delivery_ids: list[str],
    outcome_event: str | None = None,
    secondary_metric: str | None = None,
    value_per_outcome_usd: float | None = None,
    incentive_cost_per_outcome_usd: float | None = None,
) -> dict:
    """Pool the given deliveries and compute primary + secondary metrics."""
    req = case.req
    event = outcome_event or req["success_event"]
    sec_name = secondary_metric or req["secondary_metric"]
    errors = [d for d in delivery_ids if d not in case.delivery_by_id]
    if errors:
        return {"error": f"Unknown or not-visible delivery IDs for this case at as_of: {errors}"}
    if not delivery_ids:
        return {"error": "Provide at least one delivery_id."}

    dels = [case.delivery_by_id[d] for d in delivery_ids]
    spend = round(sum(d["spend_usd"] for d in dels), 2)
    outcomes = {o["delivery_id"]: o for o in case.outcomes(delivery_ids) if o["event"] == event}
    secs = {s["delivery_id"]: s for s in case.secondary(delivery_ids) if s["metric"] == sec_name}

    o_status, o_total, o_refs = [], 0, []
    for d in delivery_ids:
        o = outcomes.get(d)
        if o is None:
            o_status.append("unavailable")
            continue
        o_status.append(o["status"])
        o_refs.append(o["report_id"])
        if o["count"] is not None:
            o_total += o["count"]
    p_status = _combine_status(o_status)

    s_status, num, den, s_refs, settles = [], 0, 0, [], []
    for d in delivery_ids:
        s = secs.get(d)
        if s is None:
            s_status.append("unavailable")
            continue
        s_status.append(s["status"])
        s_refs.append(s["report_id"])
        if s["status"] == "pending" and s["settles_on"]:
            settles.append(s["settles_on"])
        if s["numerator"] is not None and s["denominator"]:
            num += s["numerator"]
            den += s["denominator"]
    sec_status = _combine_status(s_status)
    rate = round(100.0 * num / den, 2) if (sec_status == "confirmed" and den) else None
    meets = compare(rate, req["secondary_operator"], req["secondary_limit_pct"]) if sec_status == "confirmed" else None

    objective = req["objective"]
    outs = o_total if p_status == "confirmed" else None
    primary: dict = {"name": objective, "status": p_status}
    extra: dict = {}
    if objective == "cost_per_outcome":
        primary.update(unit="USD", value=round(spend / outs, 2) if outs else None)
        if p_status == "confirmed" and not outs:
            primary["status"] = "unavailable"
        extra["outcomes_per_100_usd"] = round(100.0 * outs / spend, 2) if (outs is not None and spend) else None
    elif objective == "max_confirmed_outcomes":
        primary.update(unit="count", value=outs)
        extra["outcomes_per_100_usd"] = round(100.0 * outs / spend, 2) if (outs is not None and spend) else None
        extra["cost_per_outcome_usd"] = round(spend / outs, 2) if outs else None
    elif objective == "net_value":
        v = value_per_outcome_usd if value_per_outcome_usd is not None else req["outcome_value_usd"]
        inc = incentive_cost_per_outcome_usd if incentive_cost_per_outcome_usd is not None else (req["incentive_cost_usd"] or 0.0)
        if v is None:
            # Status follows the outcome reports; only the dollar value is missing from the request columns.
            primary.update(unit="USD", value=None)
            extra["note"] = ("The request has no outcome_value_usd column value. If the question states a value per "
                             "outcome (it may differ per ad), call compute_metrics with value_per_outcome_usd for each ad. "
                             "If it refers to terms that are not stated anywhere, do not invent a value: hold the budget.")
        else:
            net = round(outs * (v - inc) - spend, 2) if outs is not None else None
            primary.update(unit="USD", value=net)
            extra["value_per_outcome_usd"] = v
            extra["incentive_cost_per_outcome_usd"] = inc
            extra["net_value_per_usd_spend"] = round(net / spend, 2) if (net is not None and spend) else None
            extra["cost_per_outcome_usd"] = round(spend / outs, 2) if outs else None

    return {
        "delivery_ids": delivery_ids,
        "ad_ids": sorted({d["ad_id"] for d in dels}),
        "scope_ids": sorted({d["scope_id"] for d in dels}),
        "spend_usd": spend,
        "impressions": sum(d["impressions"] for d in dels),
        "clicks": sum(d["clicks"] for d in dels),
        "outcome_event": event,
        "qualifying_outcomes": outs,
        "primary": primary,
        "secondary": {
            "name": sec_name, "unit": "percent", "value": rate, "status": sec_status,
            "numerator": num if sec_status == "confirmed" else None,
            "denominator": den if sec_status == "confirmed" else None,
            "operator": req["secondary_operator"], "limit": req["secondary_limit_pct"], "meets_limit": meets,
            "pending_settles_on": sorted(settles) or None,
        },
        **extra,
        "source_report_ids": o_refs + s_refs,
    }


def candidate_table(case: CaseData) -> list[dict]:
    """Per (scope, ad) metrics for every client delivery visible at as_of.

    One row per delivery, plus a pooled row when an ad has several deliveries in
    the same scope. This is a convenience summary; the agent still decides.
    """
    rows = []
    groups: dict[tuple, list[str]] = {}
    for d in case.deliveries:
        if case.ad_by_id.get(d["ad_id"], {}).get("ad_source") != "campaign":
            continue
        groups.setdefault((d["scope_id"], d["ad_id"]), []).append(d["delivery_id"])
    for (sid, aid), dids in sorted(groups.items()):
        variants = [[d] for d in dids] + ([dids] if len(dids) > 1 else [])
        for ds in variants:
            m = compute_metrics(case, ds)
            sc = case.scope_by_id[sid]
            lim = case.active_ad_limit(sid, aid)
            rows.append({
                "scope_id": sid, "ad_id": aid, "delivery_ids": ds,
                "scope_eligible": bool(sc["eligible"]), "scope_max_spend_usd": sc["max_spend_usd"],
                "ad_limit_in_force_usd": lim["max_spend_usd"] if lim else None,
                "spend_usd": m["spend_usd"], "qualifying_outcomes": m["qualifying_outcomes"],
                "primary": m["primary"], "secondary": {k: m["secondary"][k] for k in ("value", "status", "numerator", "denominator", "meets_limit", "pending_settles_on")},
                **{k: m[k] for k in ("outcomes_per_100_usd", "net_value_per_usd_spend", "cost_per_outcome_usd") if k in m},
                "report_ids": m["source_report_ids"],
            })
    return rows


# ---------- safe arithmetic ----------
_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.USub: op.neg, ast.UAdd: op.pos, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_FUNCS = {"min": min, "max": max, "round": round, "abs": abs, "sum": lambda *a: sum(a), "floor": math.floor, "ceil": math.ceil}


def safe_eval(expr: str) -> float:
    """Evaluate a plain arithmetic expression (no names, no attribute access)."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("Only numbers, + - * / ** % //, parentheses and min/max/round/abs/sum/floor/ceil are allowed.")
    if len(expr) > 500:
        raise ValueError("Expression too long.")
    return ev(ast.parse(expr, mode="eval"))
