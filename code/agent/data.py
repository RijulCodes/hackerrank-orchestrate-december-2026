"""Cutoff-aware, read-only access to the challenge dataset.

Design rule: every lookup is made *through a CaseData object*, which knows the
request's `as_of` date and hides anything published after it. The LLM never
touches SQL or files directly, so it cannot leak post-cutoff evidence.

All tables are small (a few thousand rows), so they are loaded into memory once
and shared read-only across worker threads.
"""
from __future__ import annotations

import csv
import re
import sqlite3
import threading
from functools import cached_property
from typing import Any

from . import config

_LOCK = threading.Lock()
_DB: dict[str, list[dict]] | None = None
_REQUESTS: dict[str, dict] | None = None
_BRIEFS: dict[str, str] | None = None

_TABLES = {
    "case_scopes": "case_scopes.sqlite",
    "ads": "ads.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}


def _load_db() -> dict[str, list[dict]]:
    global _DB
    with _LOCK:
        if _DB is None:
            db: dict[str, list[dict]] = {}
            for table, fname in _TABLES.items():
                path = config.DATASET_DIR / fname
                con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
                cur = con.execute(f'SELECT * FROM "{table}"')
                cols = [d[0] for d in cur.description]
                db[table] = [dict(zip(cols, row)) for row in cur]
                con.close()
            _DB = db
    return _DB


def _num(v: str | None) -> float | None:
    v = (v or "").strip()
    return float(v) if v else None


def load_requests() -> dict[str, dict]:
    """All requests (sample + scored), keyed by case_id."""
    global _REQUESTS
    with _LOCK:
        if _REQUESTS is None:
            reqs: dict[str, dict] = {}
            for path, kind in ((config.SAMPLE_REQUESTS, "sample"), (config.SCORED_REQUESTS, "scored")):
                if not path.exists():
                    continue
                with open(path, encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        reqs[r["case_id"]] = {
                            "case_id": r["case_id"],
                            "campaign_id": r["campaign_id"],
                            "question": r["question"],
                            "as_of": r["as_of"],
                            "decision_deadline": r["decision_deadline"],
                            "budget_usd": _num(r["budget_usd"]) or 0.0,
                            "objective": r["objective"],
                            "success_event": r["success_event"],
                            "outcome_value_usd": _num(r.get("outcome_value_usd")),
                            "incentive_cost_usd": _num(r.get("incentive_cost_usd")),
                            "secondary_metric": r["secondary_metric"],
                            "secondary_operator": r["secondary_operator"],
                            "secondary_limit_pct": _num(r["secondary_limit_pct"]),
                            "request_set": kind,
                        }
            _REQUESTS = reqs
    return _REQUESTS


def read_request_file(path) -> list[str]:
    """Case IDs in file order (used by the runner)."""
    with open(path, encoding="utf-8", newline="") as f:
        return [r["case_id"] for r in csv.DictReader(f)]


def load_briefs() -> dict[str, str]:
    global _BRIEFS
    with _LOCK:
        if _BRIEFS is None:
            briefs = {}
            for p in sorted(config.BRIEFS_DIR.glob("*.md")):
                text = p.read_text(encoding="utf-8")
                m = re.search(r"campaign_\d+", text)
                if m:
                    briefs[m.group(0)] = text
            _BRIEFS = briefs
    return _BRIEFS


class CaseData:
    """Everything the agent may know about one case, filtered by as_of."""

    def __init__(self, case_id: str):
        reqs = load_requests()
        if case_id not in reqs:
            raise KeyError(f"Unknown case_id {case_id}")
        self.case_id = case_id
        self.req = reqs[case_id]
        self.as_of = self.req["as_of"]
        self.campaign_id = self.req["campaign_id"]
        self.db = _load_db()

    # ---------- basic records ----------
    def brief(self) -> str:
        return load_briefs().get(self.campaign_id, "")

    @cached_property
    def scopes(self) -> list[dict]:
        return [s for s in self.db["case_scopes"] if s["case_id"] == self.case_id]

    @cached_property
    def scope_by_id(self) -> dict[str, dict]:
        return {s["scope_id"]: s for s in self.scopes}

    @cached_property
    def ads(self) -> list[dict]:
        return [a for a in self.db["ads"] if a["campaign_id"] == self.campaign_id]

    @cached_property
    def ad_by_id(self) -> dict[str, dict]:
        return {a["ad_id"]: a for a in self.ads}

    @cached_property
    def deliveries(self) -> list[dict]:
        """Client deliveries in this case's scopes that ran on or before as_of."""
        ids = set(self.scope_by_id)
        return sorted(
            (d for d in self.db["delivery_report"] if d["scope_id"] in ids and d["delivery_date"] <= self.as_of),
            key=lambda d: (d["scope_id"], d["ad_id"], d["delivery_date"]),
        )

    @cached_property
    def delivery_by_id(self) -> dict[str, dict]:
        return {d["delivery_id"]: d for d in self.deliveries + self.peer_deliveries}

    @cached_property
    def peer_ad_ids(self) -> set[str]:
        return {a["ad_id"] for a in self.ads if a["ad_source"] == "peer"}

    @cached_property
    def peer_deliveries(self) -> list[dict]:
        """Deliveries of this campaign's peer (competitor) ads, in peer scopes."""
        peer_scopes = {s["scope_id"] for s in self.db["case_scopes"] if s["case_id"] is None}
        return [
            d for d in self.db["delivery_report"]
            if d["ad_id"] in self.peer_ad_ids and d["scope_id"] in peer_scopes and d["delivery_date"] <= self.as_of
        ]

    @cached_property
    def peer_scopes(self) -> list[dict]:
        ids = {d["scope_id"] for d in self.peer_deliveries}
        return [s for s in self.db["case_scopes"] if s["scope_id"] in ids]

    # ---------- dated reports (snapshot logic) ----------
    def _snapshots(self, table: str, key: str, delivery_ids: set[str]) -> dict[tuple, list[dict]]:
        groups: dict[tuple, list[dict]] = {}
        for r in self.db[table]:
            if r["delivery_id"] in delivery_ids and r["reported_on"] <= self.as_of:
                groups.setdefault((r["delivery_id"], r[key]), []).append(r)
        for g in groups.values():
            g.sort(key=lambda r: r["reported_on"])
        return groups

    def outcomes(self, delivery_ids: list[str] | None = None) -> list[dict]:
        """Latest visible snapshot per (delivery, event), with a status."""
        ids = set(delivery_ids) if delivery_ids else set(self.delivery_by_id)
        out = []
        for (did, event), snaps in sorted(self._snapshots("outcome_reports", "event", ids).items()):
            last = snaps[-1]
            out.append({
                "report_id": last["report_id"],
                "delivery_id": did,
                "event": event,
                "stage": last["stage"],
                "count": last["count"],
                "reported_on": last["reported_on"],
                "settles_on": last["settles_on"],
                "status": _status(last["count"], last["settles_on"], self.as_of),
                "measurement_definition": last["measurement_definition"],
                "earlier_snapshots": [
                    {"report_id": s["report_id"], "count": s["count"], "reported_on": s["reported_on"]}
                    for s in snaps[:-1]
                ],
            })
        return out

    def secondary(self, delivery_ids: list[str] | None = None) -> list[dict]:
        ids = set(delivery_ids) if delivery_ids else set(self.delivery_by_id)
        out = []
        for (did, metric), snaps in sorted(self._snapshots("secondary_reports", "metric", ids).items()):
            last = snaps[-1]
            num, den = last["numerator"], last["denominator"]
            status = _status(num, last["settles_on"], self.as_of)
            if status == "confirmed" and not den:
                status = "unavailable"
            out.append({
                "report_id": last["report_id"],
                "delivery_id": did,
                "metric": metric,
                "numerator": num,
                "denominator": den,
                "rate_pct": round(100.0 * num / den, 2) if (num is not None and den) else None,
                "window_days": last["window_days"],
                "reported_on": last["reported_on"],
                "settles_on": last["settles_on"],
                "status": status,
                "earlier_snapshots": [
                    {"report_id": s["report_id"], "numerator": s["numerator"], "denominator": s["denominator"],
                     "reported_on": s["reported_on"]}
                    for s in snaps[:-1]
                ],
            })
        return out

    # ---------- spend limits ----------
    @cached_property
    def ad_limits(self) -> list[dict]:
        """One entry per (scope, ad): the limit in force at as_of, plus history.

        A limit is in force if it was reported on/before as_of AND is effective
        on/before as_of; the latest such row wins. Rows reported by as_of but
        effective later are shown as `future` (not usable for today's booking).
        """
        ids = set(self.scope_by_id)
        groups: dict[tuple, list[dict]] = {}
        for r in self.db["ad_limits"]:
            if r["scope_id"] in ids and r["reported_on"] <= self.as_of:
                groups.setdefault((r["scope_id"], r["ad_id"]), []).append(r)
        out = []
        for (sid, aid), rows in sorted(groups.items()):
            rows.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
            active = [r for r in rows if r["effective_on"] <= self.as_of]
            future = [r for r in rows if r["effective_on"] > self.as_of]
            cur = active[-1] if active else None
            out.append({
                "scope_id": sid,
                "ad_id": aid,
                "in_force": _limit_view(cur) if cur else None,
                "superseded": [_limit_view(r) for r in active[:-1]],
                "future_not_in_force": [_limit_view(r) for r in future],
            })
        return out

    def active_ad_limit(self, scope_id: str, ad_id: str) -> dict | None:
        for l in self.ad_limits:
            if l["scope_id"] == scope_id and l["ad_id"] == ad_id:
                return l["in_force"]
        return None

    # ---------- comparisons & video ----------
    @cached_property
    def ab_tests(self) -> list[dict]:
        ids = set(self.delivery_by_id)
        touching = {r["comparison_id"] for r in self.db["ab_tests"] if r["delivery_id"] in ids}
        comps: dict[str, dict] = {}
        for r in self.db["ab_tests"]:
            if r["comparison_id"] not in touching or r["reported_on"] > self.as_of:
                continue
            c = comps.setdefault(r["comparison_id"], {"comparison_id": r["comparison_id"], "reported_on": r["reported_on"], "arms": {}})
            arm = c["arms"].setdefault(r["arm_id"], {
                "arm_id": r["arm_id"], "delivery_ids": [], "assignment_method": r["assignment_method"],
                "changed_element": r["changed_element"], "held_fixed": r["held_fixed"],
            })
            arm["delivery_ids"].append(r["delivery_id"])
        for c in comps.values():
            c["arms"] = list(c["arms"].values())
            for a in c["arms"]:
                a["ad_ids"] = sorted({self.delivery_by_id[d]["ad_id"] for d in a["delivery_ids"] if d in self.delivery_by_id})
        return sorted(comps.values(), key=lambda c: c["comparison_id"])

    def video_segments(self, delivery_id: str) -> list[dict]:
        rows = [
            r for r in self.db["video_segment_metrics"]
            if r["delivery_id"] == delivery_id and r["reported_on"] <= self.as_of
        ]
        rows.sort(key=lambda r: r["segment_start_ms"])
        return [
            {**r,
             "window": f"{_mmss(r['segment_start_ms'])}–{_mmss(r['segment_end_ms'])}",
             "retention_pct": round(100.0 * r["playbacks_at_end"] / r["playbacks_at_start"], 2) if r["playbacks_at_start"] else None,
             "cta_clicks_per_100_playbacks": round(100.0 * r["cta_clicks"] / r["playbacks_at_start"], 2)
             if (r["cta_clicks"] is not None and r["playbacks_at_start"]) else None}
            for r in rows
        ]

    @cached_property
    def deliveries_with_segments(self) -> set[str]:
        ids = set(self.delivery_by_id)
        return {r["delivery_id"] for r in self.db["video_segment_metrics"] if r["delivery_id"] in ids and r["reported_on"] <= self.as_of}

    # ---------- citation registry ----------
    @cached_property
    def visible_ids(self) -> set[str]:
        """Every source ID the agent may cite for this case."""
        ids: set[str] = {self.case_id, self.campaign_id}
        ids |= set(self.scope_by_id) | {s["scope_id"] for s in self.peer_scopes}
        ids |= set(self.ad_by_id) | set(self.delivery_by_id)
        dset = set(self.delivery_by_id)
        for t, k in (("outcome_reports", "report_id"), ("secondary_reports", "report_id")):
            ids |= {r[k] for r in self.db[t] if r["delivery_id"] in dset and r["reported_on"] <= self.as_of}
        ids |= {r["segment_report_id"] for r in self.db["video_segment_metrics"] if r["delivery_id"] in dset and r["reported_on"] <= self.as_of}
        for l in self.ad_limits:
            for v in [l["in_force"], *l["superseded"], *l["future_not_in_force"]]:
                if v:
                    ids.add(v["limit_id"])
        for c in self.ab_tests:
            ids.add(c["comparison_id"])
            ids |= {a["arm_id"] for a in c["arms"]}
        return ids

    @cached_property
    def all_known_ids(self) -> set[str]:
        """Every ID in the dataset (to tell 'post-cutoff' apart from 'made up')."""
        ids: set[str] = set()
        for t, k in (("case_scopes", "scope_id"), ("ads", "ad_id"), ("delivery_report", "delivery_id"),
                     ("outcome_reports", "report_id"), ("secondary_reports", "report_id"), ("ad_limits", "limit_id"),
                     ("ab_tests", "comparison_id"), ("ab_tests", "arm_id"), ("video_segment_metrics", "segment_report_id")):
            ids |= {r[k] for r in self.db[t]}
        return ids


def _status(value: Any, settles_on: str | None, as_of: str) -> str:
    if value is not None:
        return "confirmed"
    if settles_on:
        return "pending"  # settles_on is after the last visible snapshot
    return "unavailable"


def _limit_view(r: dict) -> dict:
    return {k: r[k] for k in ("limit_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "reason")}


def _mmss(ms: int) -> str:
    s = ms / 1000.0
    m, sec = divmod(s, 60)
    return f"{int(m):02d}:{sec:05.2f}" if sec != int(sec) else f"{int(m):02d}:{int(sec):02d}"
