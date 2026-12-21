"""Checks a proposed plan against the hard constraints before it is accepted.

errors   -> the plan is rejected and returned to the agent to fix
            (budget, eligibility, caps, settled-evidence rule, schema, citations)
warnings -> the agent must look again, but may keep its plan by resubmitting
            with acknowledge_warnings=true (e.g. unused room for a qualifying ad)

Python also *computes* unallocated_budget_usd from the allocations, so that
number can never be wrong.
"""
from __future__ import annotations

import math

from .calc import compute_metrics
from .data import CaseData

STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
EPS = 0.005


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def clean_amount(x: float) -> float | int:
    x = round(float(x), 2)
    return int(x) if x == int(x) else x


def normalize_allocations(raw) -> list[dict]:
    out = []
    for a in raw or []:
        if not isinstance(a, dict):
            continue
        scope = a.get("scope")
        sid = scope.get("scope_id") if isinstance(scope, dict) else (a.get("scope_id") or scope)
        out.append({
            "ad_variant_id": a.get("ad_variant_id") or a.get("ad_id"),
            "scope": {"scope_id": sid},
            "allocation_usd": a.get("allocation_usd"),
        })
    return out


def best_evidence(case: CaseData, scope_id: str, ad_id: str) -> dict | None:
    """Settled, limit-passing evidence for an ad in a scope (single or pooled delivery)."""
    dids = [d["delivery_id"] for d in case.deliveries if d["scope_id"] == scope_id and d["ad_id"] == ad_id]
    if not dids:
        return None
    options = [[d] for d in dids] + ([dids] if len(dids) > 1 else [])
    results = [compute_metrics(case, ds) for ds in options]
    good = [m for m in results if m["primary"]["status"] == "confirmed" and m["secondary"]["meets_limit"] is True]
    return {"qualifies": bool(good), "metrics": (good or results)[-1], "all": results}


def _primary_better(objective: str, a: dict, b: dict) -> bool:
    """Is candidate metrics a strictly better on efficiency than b?"""
    if objective == "cost_per_outcome":
        va, vb = a["primary"]["value"], b["primary"]["value"]
        return va is not None and vb is not None and va < vb - 1e-9
    if objective == "net_value":
        va, vb = a.get("net_value_per_usd_spend"), b.get("net_value_per_usd_spend")
    else:
        va, vb = a.get("outcomes_per_100_usd"), b.get("outcomes_per_100_usd")
    return va is not None and vb is not None and va > vb + 1e-9


def validate_plan(case: CaseData, plan: dict, retrieved: set[str] | None = None,
                  retrieved_comparisons: set[str] | None = None) -> tuple[list[str], list[str], dict]:
    errors: list[str] = []
    warnings: list[str] = []
    req = case.req
    budget = float(req["budget_usd"])

    if not isinstance(plan, dict):
        return ["Plan must be a JSON object."], [], {}

    allocs = normalize_allocations(plan.get("allocations"))
    for key in ("decision_metrics", "creative_recommendations", "comparisons", "evidence_refs"):
        v = plan.get(key, [])
        if not isinstance(v, list) or any(not isinstance(x, dict) for x in v):
            errors.append(f"`{key}` must be an array of objects (use [] when empty).")
    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("`rationale` must be a non-empty string.")

    # ---------- allocations ----------
    per_scope: dict[str, float] = {}
    per_pair: dict[tuple, float] = {}
    total = 0.0
    for a in allocs:
        ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]
        tag = f"allocation ({ad}, {sid})"
        if not _num(amt) or amt <= 0:
            errors.append(f"{tag}: allocation_usd must be a positive number (drop zero allocations).")
            continue
        if ad not in case.ad_by_id:
            errors.append(f"{tag}: {ad} is not an ad of {case.campaign_id}.")
            continue
        if case.ad_by_id[ad]["ad_source"] != "campaign":
            errors.append(f"{tag}: {ad} is a peer/competitor ad and cannot be funded.")
        if sid not in case.scope_by_id:
            errors.append(f"{tag}: {sid} is not a scope of {case.case_id}.")
            continue
        sc = case.scope_by_id[sid]
        if not sc["eligible"]:
            errors.append(f"{tag}: scope {sid} is not eligible (eligible=0).")
        if (ad, sid) in per_pair:
            errors.append(f"{tag}: duplicate entry; merge into one allocation.")
        per_pair[(ad, sid)] = per_pair.get((ad, sid), 0) + amt
        per_scope[sid] = per_scope.get(sid, 0) + amt
        total += amt

    for sid, amt in per_scope.items():
        cap = case.scope_by_id[sid]["max_spend_usd"]
        if cap is not None and amt > cap + EPS:
            errors.append(f"Scope {sid}: total allocated ${amt:g} exceeds the scope cap ${cap:g}.")
    for (ad, sid), amt in per_pair.items():
        lim = case.active_ad_limit(sid, ad)
        if lim and lim["max_spend_usd"] is not None and amt > lim["max_spend_usd"] + EPS:
            errors.append(f"({ad}, {sid}): ${amt:g} exceeds the ad limit in force {lim['limit_id']} (${lim['max_spend_usd']:g}).")
        if lim and lim["remaining_capacity"] == 0:
            errors.append(f"({ad}, {sid}): limit {lim['limit_id']} has remaining_capacity 0.")
        if lim and lim["remaining_capacity"]:
            ev = best_evidence(case, sid, ad)
            cpo = None
            if ev:
                m = ev["metrics"]
                cpo = m["primary"]["value"] if req["objective"] == "cost_per_outcome" else m.get("cost_per_outcome_usd")
            if cpo and amt > lim["remaining_capacity"] * cpo + EPS:
                warnings.append(
                    f"({ad}, {sid}): limit {lim['limit_id']} allows only {lim['remaining_capacity']} more outcomes; at "
                    f"${cpo:g} per outcome that is about ${lim['remaining_capacity'] * cpo:.2f}. Check whether the spend should be lower.")
        ev = best_evidence(case, sid, ad)
        if ev is None:
            warnings.append(f"({ad}, {sid}): no delivery of this ad in this scope is visible at as_of; make sure the plan cites evidence that supports funding it here.")
        elif not ev["qualifies"]:
            m = ev["metrics"]
            errors.append(
                f"({ad}, {sid}): its evidence in this scope is not settled and passing at as_of "
                f"(primary {m['primary']['status']}, secondary {m['secondary']['status']} value={m['secondary']['value']} "
                f"meets_limit={m['secondary']['meets_limit']}). Unsupported spend must stay unallocated.")

    if total > budget + EPS:
        errors.append(f"Total allocated ${total:g} exceeds the budget ${budget:g}.")

    # ---------- soft optimality checks ----------
    remaining = budget - total
    if remaining > 0.5 and not errors:
        for sid, sc in case.scope_by_id.items():
            if not sc["eligible"] or not sc["max_spend_usd"]:
                continue
            room = sc["max_spend_usd"] - per_scope.get(sid, 0)
            if room <= 0.5:
                continue
            for ad, a in case.ad_by_id.items():
                if a["ad_source"] != "campaign":
                    continue
                lim = case.active_ad_limit(sid, ad)
                pair_room = room if not lim or lim["max_spend_usd"] is None else min(room, lim["max_spend_usd"] - per_pair.get((ad, sid), 0))
                if pair_room <= 0.5:
                    continue
                ev = best_evidence(case, sid, ad)
                if ev and ev["qualifies"]:
                    warnings.append(
                        f"Unused room: scope {sid} has ${room:g} left and {ad} has settled evidence there that meets the "
                        f"secondary limit ({ev['metrics']['primary']['name']}={ev['metrics']['primary']['value']}), while "
                        f"${remaining:g} of budget is unallocated. Fund it, or state in the rationale why not (e.g. a constraint in the question).")
                    break
    funded_scopes = {sid for (_, sid) in per_pair}
    for sid in funded_scopes:
        funded = {ad: best_evidence(case, sid, ad) for (ad, s) in per_pair if s == sid}
        for ad, a in case.ad_by_id.items():
            if a["ad_source"] != "campaign" or ad in funded:
                continue
            ev = best_evidence(case, sid, ad)
            if not (ev and ev["qualifies"]):
                continue
            lim = case.active_ad_limit(sid, ad)
            if lim and (lim["max_spend_usd"] == 0 or lim["remaining_capacity"] == 0):
                continue
            for fad, fev in funded.items():
                if fev and fev["qualifies"] and _primary_better(req["objective"], ev["metrics"], fev["metrics"]):
                    warnings.append(
                        f"In scope {sid}, unfunded {ad} has better settled evidence than funded {fad} "
                        f"({ev['metrics']['primary']} vs {fev['metrics']['primary']}). Double-check the choice.")

    # ---------- decision metrics ----------
    unit_for = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}
    for i, m in enumerate(plan.get("decision_metrics") or []):
        if not isinstance(m, dict):
            continue
        # formatting only: fill units Python knows, so a missing unit never costs a turn
        if isinstance(m.get("secondary"), dict):
            m["secondary"].setdefault("unit", "percent")
        if isinstance(m.get("primary"), dict) and m["primary"].get("name") in unit_for:
            m["primary"].setdefault("unit", unit_for[m["primary"]["name"]])
        for part in ("primary", "secondary"):
            p = m.get(part)
            if not isinstance(p, dict):
                errors.append(f"decision_metrics[{i}].{part} must be an object.")
                continue
            for k in ("name", "value", "unit", "status"):
                if k not in p:
                    errors.append(f"decision_metrics[{i}].{part} is missing `{k}`.")
            if p.get("status") not in STATUSES:
                errors.append(f"decision_metrics[{i}].{part}.status must be one of {sorted(STATUSES)}.")
            if p.get("status") == "pending" and p.get("value") is not None:
                errors.append(f"decision_metrics[{i}].{part}: a pending value must be null.")
        s = m.get("secondary") or {}
        if isinstance(s, dict):
            for k in ("operator", "limit", "meets_limit"):
                if k not in s:
                    errors.append(f"decision_metrics[{i}].secondary is missing `{k}`.")
            if s.get("meets_limit") not in (True, False, None):
                errors.append(f"decision_metrics[{i}].secondary.meets_limit must be true, false or null.")
            if s.get("status") in ("pending", "unavailable") and s.get("meets_limit") is not None:
                errors.append(f"decision_metrics[{i}].secondary: meets_limit must be null when status is {s.get('status')}.")

    # ---------- comparisons ----------
    for i, c in enumerate(plan.get("comparisons") or []):
        if not isinstance(c, dict):
            continue
        st = c.get("status")
        if st not in ("analyzed", "proposed"):
            errors.append(f"comparisons[{i}].status must be 'analyzed' or 'proposed'.")
        for k in ("arms", "varied", "held_fixed"):
            v = c.get(k)
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                errors.append(f"comparisons[{i}].{k} must be a list of strings.")
        if st == "analyzed":
            if c.get("comparison_id") not in case.visible_ids:
                errors.append(f"comparisons[{i}]: analyzed comparison_id {c.get('comparison_id')!r} is not a completed comparison visible at as_of.")
            if not c.get("finding"):
                errors.append(f"comparisons[{i}]: analyzed comparisons need a `finding`.")
        if st == "proposed":
            if c.get("comparison_id") is not None:
                errors.append(f"comparisons[{i}]: proposed tests must use comparison_id null.")
            if not c.get("decision_rule"):
                errors.append(f"comparisons[{i}]: proposed tests need a `decision_rule`.")

    # ---------- completeness (only for live agent runs, where we know what was retrieved) ----------
    if retrieved is not None:
        dm = {(m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id") if isinstance(m.get("scope"), dict) else m.get("scope_id")): m
              for m in plan.get("decision_metrics") or [] if isinstance(m, dict)}
        cited_ids = {r.get("source_id") for r in plan.get("evidence_refs") or [] if isinstance(r, dict)}
        for (ad, sid) in per_pair:
            if (ad, sid) not in dm:
                if (None, sid) in dm:
                    errors.append(f"decision_metrics entries for {sid} are missing `ad_variant_id`: set \"ad_variant_id\": \"{ad}\" on the entry for the funded ad.")
                else:
                    errors.append(f"Funded ({ad}, {sid}) has no decision_metrics entry; add one with \"ad_variant_id\": \"{ad}\", \"scope\": {{\"scope_id\": \"{sid}\"}}, primary and secondary.")
                continue
            ev = best_evidence(case, sid, ad)
            if not ev:
                continue
            missing = [r for r in ev["metrics"]["source_report_ids"] if r not in cited_ids]
            if missing:
                warnings.append(f"Funded ({ad}, {sid}): cite the reports behind its metrics in evidence_refs: {missing}.")
            pv = (dm[(ad, sid)].get("primary") or {}).get("value")
            options = [m["primary"]["value"] for m in ev["all"] if m["primary"]["value"] is not None]
            if _num(pv) and options and not any(abs(pv - o) <= max(0.011, 0.01 * abs(o)) for o in options):
                warnings.append(f"Funded ({ad}, {sid}): primary value {pv} does not match the computed value(s) {options}; use compute_metrics.")
        analyzed = {c.get("comparison_id") for c in plan.get("comparisons") or [] if isinstance(c, dict) and c.get("status") == "analyzed"}
        funded_ads = {ad for (ad, _) in per_pair}
        for comp in case.ab_tests:
            cid = comp["comparison_id"]
            arm_ads = {a for arm in comp["arms"] for a in arm["ad_ids"]}
            relevant = cid in (retrieved_comparisons or set()) or bool(arm_ads & funded_ads)
            if relevant and cid not in analyzed:
                how = "" if cid in (retrieved_comparisons or set()) else " (call get_ab_tests first)"
                warnings.append(f"Completed comparison {cid} involves {sorted(arm_ads)}; add an 'analyzed' comparisons entry with both arms' primary and secondary results{how}, or explain why it is not relevant.")
        for i, c in enumerate(plan.get("comparisons") or []):
            if isinstance(c, dict) and c.get("status") == "analyzed":
                comp = next((x for x in case.ab_tests if x["comparison_id"] == c.get("comparison_id")), None)
                if comp:
                    arm_ids = {a["arm_id"] for a in comp["arms"]}
                    bad = [a for a in c.get("arms") or [] if a not in arm_ids]
                    if bad:
                        errors.append(f"comparisons[{i}]: arms {bad} are not arms of {comp['comparison_id']} (use {sorted(arm_ids)}).")

    # ---------- citations ----------
    media_paths = {a["media_path"] for a in case.ads if a["media_path"]}
    cited = [r.get("source_id") for r in plan.get("evidence_refs") or [] if isinstance(r, dict)]
    cited += [r.get("source_id") for r in plan.get("creative_recommendations") or [] if isinstance(r, dict) and r.get("source_id")]
    for sidx in cited:
        if (sidx in case.visible_ids or sidx in media_paths) and retrieved is not None and sidx not in retrieved:
            errors.append(f"Cited {sidx!r} was never returned by a tool you called. Cite only evidence you retrieved and used.")
            continue
        if sidx in case.visible_ids or sidx in media_paths:
            continue
        if sidx in case.all_known_ids:
            errors.append(f"Cited {sidx!r} is not visible for this case at as_of (published after the cutoff or outside this case's scopes). Remove it.")
        else:
            errors.append(f"Cited source_id {sidx!r} does not exist. Cite real record IDs from the tools.")
    for i, r in enumerate(plan.get("evidence_refs") or []):
        if isinstance(r, dict) and not r.get("detail"):
            errors.append(f"evidence_refs[{i}] needs a `detail` describing what it supports.")

    normalized = {
        "allocations": [
            {"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope"]["scope_id"]}, "allocation_usd": clean_amount(a["allocation_usd"])}
            for a in allocs if _num(a["allocation_usd"]) and a["allocation_usd"] > 0
        ],
        "unallocated_budget_usd": clean_amount(budget - total) if not errors else None,
        "decision_metrics": plan.get("decision_metrics") or [],
        "creative_recommendations": plan.get("creative_recommendations") or [],
        "comparisons": plan.get("comparisons") or [],
        "evidence_refs": plan.get("evidence_refs") or [],
        "rationale": (rationale or "").strip(),
    }
    return errors, warnings, normalized
