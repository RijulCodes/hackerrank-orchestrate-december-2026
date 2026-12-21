"""Tools the Gemini agent can call. Each tool is a thin view over CaseData.

`TOOL_DECLARATIONS` is what Gemini sees (name, description, JSON schema).
`ToolBox.call(name, args)` executes a call and returns a JSON-serialisable dict.
All data returned is already filtered to the case's as_of cutoff.
"""
from __future__ import annotations

import json
import re
from typing import Any

from google.genai import types

from . import media
from .llm import BudgetExhausted, QuotaExhausted
from .calc import candidate_table, compute_metrics, safe_eval
from .data import CaseData
from .validator import validate_plan

_STR_LIST = {"type": "array", "items": {"type": "string"}}

_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "allocations": {
            "type": "array",
            "description": "Funded placements. Use [] to hold all budget.",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                    "allocation_usd": {"type": "number"},
                },
                "required": ["ad_variant_id", "scope_id", "allocation_usd"],
            },
        },
        "decision_metrics": {
            "type": "array",
            "description": "One entry per ad+scope that affected the decision (funded AND key rejected options). "
                           "Each: {ad_variant_id, scope:{scope_id}, spend_usd, qualifying_outcomes, "
                           "primary:{name,value,unit,status}, secondary:{name,value,unit,status,operator,limit,meets_limit}}.",
            "items": {"type": "object"},
        },
        "creative_recommendations": {
            "type": "array",
            "description": "Each: {ad_variant_id (or null for a new idea), element, proposed_change, reference "
                           "(timestamp / verbatim copy / image detail), reason, source_id}.",
            "items": {"type": "object"},
        },
        "comparisons": {
            "type": "array",
            "description": "Analyzed: {status:'analyzed', comparison_id, arms:[arm ids], varied:[..], held_fixed:[..], finding}. "
                           "Proposed: {status:'proposed', comparison_id:null, arms:[short names], varied, held_fixed, decision_rule, "
                           "plus estimated_cost_usd, available_for_test_usd, fits_budget when prices are given, and fits_deadline "
                           "when a result deadline is given}.",
            "items": {"type": "object"},
        },
        "evidence_refs": {
            "type": "array",
            "description": "Each: {source_id, detail}. source_id must be a real record ID returned by the tools.",
            "items": {"type": "object"},
        },
        "rationale": {"type": "string", "description": "2-4 short plain sentences: goal, budget, secondary limit, what would change the plan."},
    },
    "required": ["allocations", "decision_metrics", "creative_recommendations", "comparisons", "evidence_refs", "rationale"],
}

_DECLS: list[dict] = [
    {"name": "get_case_context", "description": "START HERE (one call). Returns the campaign brief, this case's scopes (eligible flag, max_spend_usd cap), the campaign's ads (client and peer, copy, CTA, media), ad-specific limits (in force / superseded / not yet in force), Python-computed candidate metrics for every client ad delivery in these scopes (spend, qualifying outcomes for the success_event, primary metric, secondary rate, statuses, meets_limit, and the report IDs behind them), the IDs of completed A/B comparisons, and which deliveries have video segment data.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "list_ads", "description": "The campaign's ads: ad_id, ad_source (campaign = fundable client ad, peer = competitor benchmark only), brand, ad copy, CTA, media files.",
     "parameters": {"type": "object", "properties": {"include_peer": {"type": "boolean"}}}},
    {"name": "get_deliveries", "description": "Delivery records (delivery_id, scope_id, ad_id, date, impressions, clicks, interactions, video_starts, spend) visible at as_of. Optional filters.",
     "parameters": {"type": "object", "properties": {"scope_ids": _STR_LIST, "ad_ids": _STR_LIST}}},
    {"name": "get_outcome_reports", "description": "Funnel and outcome counts per delivery and event (latest snapshot at as_of; earlier snapshots listed). count=null with settles_on means pending. Includes measurement definitions.",
     "parameters": {"type": "object", "properties": {"delivery_ids": _STR_LIST}, "required": ["delivery_ids"]}},
    {"name": "get_secondary_reports", "description": "Secondary metric numerator/denominator/rate per delivery (latest snapshot at as_of). numerator=null with settles_on means pending.",
     "parameters": {"type": "object", "properties": {"delivery_ids": _STR_LIST}, "required": ["delivery_ids"]}},
    {"name": "compute_metrics", "description": "Exact calculator. Pools the given deliveries and returns spend, qualifying outcomes, primary metric (per the request objective) and secondary rate with limit check. Override outcome_event / secondary_metric / value per outcome only when the request says so.",
     "parameters": {"type": "object", "properties": {
         "delivery_ids": _STR_LIST, "outcome_event": {"type": "string"}, "secondary_metric": {"type": "string"},
         "value_per_outcome_usd": {"type": "number"}, "incentive_cost_per_outcome_usd": {"type": "number"}},
         "required": ["delivery_ids"]}},
    {"name": "calculate", "description": "Evaluate an arithmetic expression exactly, e.g. '100*(2+1)/16' or 'round(180-55-110, 2)'. Use for every derived number (gaps, stress tests, per-$100 rates, test costs).",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "get_ab_tests", "description": "Completed A/B comparisons involving this case's deliveries, visible at as_of: arms, assigned deliveries, what changed, what was held fixed, plus computed per-arm metrics.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_video_segments", "description": "Per-timestamp-window video engagement for one delivery: playbacks at start/end, retention, CTA clicks and CTA clicks per 100 playbacks. Windows are measured from the start of the original video.",
     "parameters": {"type": "object", "properties": {"delivery_id": {"type": "string"}}, "required": ["delivery_id"]}},
    {"name": "inspect_creative", "description": "Look at the actual image/video/carousel of an ad (client or peer) with a vision model: timeline with mm:ss, verbatim on-screen text, people, objects, offers, names/places. Pass `question` for one specific detail.",
     "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}, "question": {"type": "string"}}, "required": ["ad_id"]}},
    {"name": "get_peer_benchmarks", "description": "Peer/competitor ads for this campaign with their deliveries, outcome reports (with measurement definitions) and secondary reports. Benchmark only when goal, audience and measurement window are comparable.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "submit_plan", "description": "Submit the final plan. Python validates budget, eligibility, caps, settled-evidence rule, schema and citations and computes unallocated_budget_usd. Errors must be fixed and resubmitted. Warnings must be reviewed: fix, or resubmit with acknowledge_warnings=true if the plan is still right.",
     "parameters": {"type": "object", "properties": {"plan": _PLAN_SCHEMA, "acknowledge_warnings": {"type": "boolean"}}, "required": ["plan"]}},
]

TOOL_DECLARATIONS = [types.FunctionDeclaration(name=d["name"], description=d["description"], parameters_json_schema=d["parameters"]) for d in _DECLS]
TOOL_NAMES = [d["name"] for d in _DECLS]


_ID_RE = re.compile(r"\b(?:case|campaign|scope|ad|delivery|arm)_\d+\b|\b(?:outcome-report|secondary-report|ad-limit|ab-test|video-segment)_\d+\b")


class ToolBox:
    def __init__(self, case: CaseData, tracker=None):
        self.case = case
        self.tracker = tracker
        self.accepted_plan: dict | None = None
        self.last_warnings: list[str] = []
        self.shown_warnings: set[str] = set()
        self.submissions = 0
        self.called: list[str] = []
        # IDs that appeared in results the model actually received (plus the request itself)
        self.retrieved: set[str] = {case.case_id, case.campaign_id}
        self.retrieved_comparisons: set[str] = set()

    def call(self, name: str, args: dict[str, Any]) -> dict:
        self.called.append(name)
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"error": f"Unknown tool {name}. Available: {TOOL_NAMES}"}
        try:
            result = fn(**(args or {}))
            if name != "submit_plan":
                self._note_retrieved(name, result)
            return result
        except BudgetExhausted:
            raise  # spend cap: always stop the run
        except QuotaExhausted as e:
            if name == "inspect_creative":
                # The media model's free daily quota is used up: tell the agent instead of stopping the run.
                return {"error": f"Creative inspection is unavailable today (media model quota exhausted: {e}). "
                                 "Do not describe visual details you have not seen; rely on video segment metrics, "
                                 "ad copy and reports, and say in the rationale that the creative was not inspected."}
            raise  # agent-model quota: stop the run instead of telling the model
        except TypeError as e:
            return {"error": f"Bad arguments for {name}: {e}"}
        except Exception as e:  # tool errors go back to the model, not up the stack
            return {"error": f"{type(e).__name__}: {e}"}

    def _note_retrieved(self, name: str, result: dict) -> None:
        text = json.dumps(result, ensure_ascii=False, default=str)
        self.retrieved |= {i for i in _ID_RE.findall(text) if i in self.case.visible_ids}
        self.retrieved |= {p for p in re.findall(r"media/[^\s\"']+", text)}
        if name == "get_ab_tests":
            self.retrieved_comparisons |= {c["comparison_id"] for c in result.get("comparisons", [])}

    # ----- retrieval -----
    def t_get_case_context(self):
        c = self.case
        return {
            "as_of": c.as_of,
            "brief_markdown": c.brief(),
            "scopes": c.scopes,
            "scope_cap_note": ("max_spend_usd is the cap on NEW spend in this decision. Historical delivery spend does "
                               "NOT reduce it: an eligible scope with max_spend_usd 110 can take up to $110 today."),
            "ads": [{k: a[k] for k in ("ad_id", "ad_source", "brand", "ad_copy", "cta")} | {"media_files": media.split_paths(a["media_path"])} for a in c.ads],
            "ad_limits": c.ad_limits,
            "ad_limits_note": "Scopes/ads without an entry have only the scope cap. Only `in_force` applies to today's booking.",
            "candidates": self.t_get_candidate_summary(),
            "completed_comparison_ids": [x["comparison_id"] for x in c.ab_tests],
            "deliveries_with_video_segments": sorted(c.deliveries_with_segments),
            "peer_delivery_count": len(c.peer_deliveries),
        }

    def t_get_brief(self):
        return {"campaign_id": self.case.campaign_id, "brief_markdown": self.case.brief()}

    def t_list_scopes(self):
        return {"as_of": self.case.as_of, "scopes": self.case.scopes}

    def t_list_ads(self, include_peer: bool = True):
        ads = [a for a in self.case.ads if include_peer or a["ad_source"] == "campaign"]
        return {"ads": [{**a, "media_files": media.split_paths(a["media_path"])} for a in ads]}

    def t_get_ad_limits(self, scope_ids: list[str] | None = None):
        ls = self.case.ad_limits
        if scope_ids:
            ls = [l for l in ls if l["scope_id"] in set(scope_ids)]
        return {"as_of": self.case.as_of, "ad_limits": ls,
                "note": "Scopes/ads without an entry have only the scope cap. Only `in_force` applies to today's booking."}

    def t_get_candidate_summary(self):
        return {"objective": self.case.req["objective"], "success_event": self.case.req["success_event"],
                "secondary": f"{self.case.req['secondary_metric']} {self.case.req['secondary_operator']} {self.case.req['secondary_limit_pct']}%",
                "rows": candidate_table(self.case)}

    def t_get_deliveries(self, scope_ids: list[str] | None = None, ad_ids: list[str] | None = None):
        ds = self.case.deliveries
        if scope_ids:
            ds = [d for d in ds if d["scope_id"] in set(scope_ids)]
        if ad_ids:
            ds = [d for d in ds if d["ad_id"] in set(ad_ids)]
        return {"deliveries": [{**d, "has_video_segments": d["delivery_id"] in self.case.deliveries_with_segments} for d in ds]}

    def t_get_outcome_reports(self, delivery_ids: list[str]):
        return {"reports": self.case.outcomes(delivery_ids)}

    def t_get_secondary_reports(self, delivery_ids: list[str]):
        return {"reports": self.case.secondary(delivery_ids)}

    def t_compute_metrics(self, delivery_ids: list[str], **kw):
        return compute_metrics(self.case, delivery_ids, **kw)

    def t_calculate(self, expression: str):
        return {"expression": expression, "result": safe_eval(expression)}

    def t_get_ab_tests(self):
        out = []
        for c in self.case.ab_tests:
            arms = []
            for a in c["arms"]:
                vis = [d for d in a["delivery_ids"] if d in self.case.delivery_by_id]
                arms.append({**a, "metrics": compute_metrics(self.case, vis) if vis else None})
            out.append({**c, "arms": arms})
        return {"comparisons": out}

    def t_get_video_segments(self, delivery_id: str):
        if delivery_id not in self.case.delivery_by_id:
            return {"error": f"{delivery_id} is not a delivery visible for this case."}
        d = self.case.delivery_by_id[delivery_id]
        return {"delivery_id": delivery_id, "ad_id": d["ad_id"], "segments": self.case.video_segments(delivery_id)}

    def t_inspect_creative(self, ad_id: str, question: str | None = None):
        ad = self.case.ad_by_id.get(ad_id)
        if not ad:
            return {"error": f"{ad_id} is not an ad of this campaign."}
        base = {"ad_id": ad_id, "ad_source": ad["ad_source"], "ad_copy": ad["ad_copy"], "cta": ad["cta"],
                "media_files": media.split_paths(ad["media_path"])}
        desc = media.describe_media(ad["media_path"], tracker=self.tracker, case_id=self.case.case_id)
        base["creative"] = desc
        if question:
            base["answer"] = media.ask_media(ad["media_path"], question, tracker=self.tracker, case_id=self.case.case_id)
        return base

    def t_get_peer_benchmarks(self):
        peers = [a for a in self.case.ads if a["ad_source"] == "peer"]
        dids = [d["delivery_id"] for d in self.case.peer_deliveries]
        return {"peer_ads": peers, "peer_scopes": self.case.peer_scopes, "peer_deliveries": self.case.peer_deliveries,
                "outcome_reports": self.case.outcomes(dids) if dids else [],
                "secondary_reports": self.case.secondary(dids) if dids else []}

    # ----- final answer -----
    def t_submit_plan(self, plan: dict, acknowledge_warnings: bool = False):
        self.submissions += 1
        errors, warnings, normalized = validate_plan(self.case, plan, retrieved=self.retrieved,
                                                     retrieved_comparisons=self.retrieved_comparisons)
        if errors:
            return {"accepted": False, "errors": errors, "warnings": warnings,
                    "instruction": "Fix every error and call submit_plan again."}
        # An acknowledgement only counts for warnings the model has already been shown.
        unseen = [w for w in warnings if w not in self.shown_warnings]
        if warnings and (not acknowledge_warnings or unseen):
            self.shown_warnings.update(warnings)
            self.last_warnings = warnings
            return {"accepted": False, "errors": [], "warnings": warnings,
                    "instruction": "Review the warnings. Revise the plan, or resubmit with acknowledge_warnings=true if it is still correct, and explain why in the rationale."}
        self.accepted_plan = {**normalized, "validator_warnings": warnings}
        return {"accepted": True, "unallocated_budget_usd": normalized["unallocated_budget_usd"]}
