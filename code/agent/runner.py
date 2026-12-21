"""The agent loop for one case, plus traces and checkpoint files.

Loop: Gemini sees the request + tool declarations, decides which tools to call,
Python executes them and returns results, until Gemini submits a plan that the
validator accepts. Every model turn and tool call is written to a JSONL trace.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

from google.genai import types

from . import config, llm
from .data import CaseData
from .output import fallback_plan
from .prompts import system_prompt, user_prompt
from .tools import TOOL_DECLARATIONS, ToolBox

MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "12"))
SOFT_TURNS = int(os.environ.get("AGENT_SOFT_TURNS", "6"))          # after this, ask the model to submit
CASE_SOFT_COST = float(os.environ.get("CASE_SOFT_COST_USD", "0.03"))  # same, by estimated case spend
MAX_NUDGES = 3
WRAP_UP_NOTE = ("Turn/cost budget for this case is nearly used. Stop investigating and call submit_plan now "
                "with the evidence you already have; hold any spend you cannot support.")


class Trace:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, **data):
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **data}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _agent_config(model: str) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system_prompt(),
        tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="AUTO")),
        # Gemma models reject a thinking level; Gemini models use LOW.
        thinking_config=None if model.startswith("gemma") else
        types.ThinkingConfig(thinking_level=os.environ.get("AGENT_THINKING", "LOW")),
    )


def run_case(case_id: str, run_dir: Path, tracker: llm.UsageTracker, model: str | None = None) -> dict:
    model = model or config.agent_model()
    trace = Trace(run_dir / "traces" / f"{case_id}.jsonl")
    t0 = time.time()
    case = CaseData(case_id)
    box = ToolBox(case, tracker=tracker)
    trace.write("start", case_id=case_id, model=model, request=case.req)
    cfg = _agent_config(model)
    prompt = user_prompt(case.req)
    if os.environ.get("PREFETCH_CONTEXT", "1") == "1":
        # Every case starts with get_case_context, so run it locally and include the result in the
        # first message: one model call fewer per case. The model still picks every other tool.
        ctx = box.call("get_case_context", {})
        trace.write("tool_call", turn=0, name="get_case_context", args={}, result=ctx)
        prompt += ("\n\nCase context (get_case_context was already called for you; do not call it again):\n"
                   + json.dumps(ctx, ensure_ascii=False, separators=(",", ":"), default=str))
    contents: list[types.Content] = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    nudges = 0
    error = None
    turns = 0
    try:
        for turns in range(1, MAX_TURNS + 1):
            resp = llm.generate(model=model, contents=contents, cfg=cfg, tracker=tracker, case_id=case_id, purpose="agent_turn")
            cand = resp.candidates[0] if resp.candidates else None
            content = cand.content if cand else None
            parts = list(content.parts or []) if content else []
            calls = [p.function_call for p in parts if p.function_call]
            text = "".join(p.text or "" for p in parts if p.text and not p.thought)
            u = resp.usage_metadata
            trace.write("model_turn", turn=turns, finish_reason=str(cand.finish_reason) if cand else None, text=text or None,
                        function_calls=[{"name": c.name, "args": c.args} for c in calls],
                        usage={"prompt": getattr(u, "prompt_token_count", None), "cached": getattr(u, "cached_content_token_count", None),
                               "output": getattr(u, "candidates_token_count", None), "thinking": getattr(u, "thoughts_token_count", None)})
            if not calls:
                if box.accepted_plan:
                    break
                nudges += 1
                if nudges > MAX_NUDGES:
                    error = "Model stopped without an accepted plan."
                    break
                if content and parts:
                    contents.append(content)
                contents.append(types.Content(role="user", parts=[types.Part.from_text(
                    text="Continue using the tools. You must finish by calling submit_plan with a complete plan.")]))
                continue
            contents.append(content)
            resp_parts = []
            wrap_up = turns >= SOFT_TURNS or tracker.case_cost.get(case_id, 0.0) >= CASE_SOFT_COST
            for c in calls:
                args = dict(c.args or {})
                result = box.call(c.name, args)
                if wrap_up and not box.accepted_plan:
                    result = {**result, "_note": WRAP_UP_NOTE}
                trace.write("tool_call", turn=turns, name=c.name, args=args, result=result)
                resp_parts.append(types.Part.from_function_response(name=c.name, response={"result": result}, id=c.id))
            contents.append(types.Content(role="user", parts=resp_parts))
            if box.accepted_plan:
                break
        else:
            error = f"Reached {MAX_TURNS} turns without an accepted plan."
    except llm.QuotaExhausted as e:
        trace.write("aborted_quota", error=str(e), turns=turns)
        raise  # the case is left unrun (no checkpoint) so a later run resumes it
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        trace.write("exception", error=error, traceback=traceback.format_exc())

    if box.accepted_plan:
        status, plan = "ok", box.accepted_plan
    else:
        status, plan = "failed", fallback_plan(case.req, error or "no accepted plan")
    result = {
        "case_id": case_id, "status": status, "error": error, "model": model, "turns": turns,
        "tool_calls": box.called, "submissions": box.submissions, "seconds": round(time.time() - t0, 1),
        "est_cost_usd": round(tracker.case_cost.get(case_id, 0.0), 6), "plan": plan,
    }
    trace.write("final", **{k: v for k, v in result.items() if k != "plan"}, plan=plan)
    return result


# ---------- checkpoints ----------
def checkpoint_path(run_dir: Path, case_id: str) -> Path:
    return run_dir / "cases" / f"{case_id}.json"


def save_checkpoint(run_dir: Path, result: dict) -> None:
    p = checkpoint_path(run_dir, result["case_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)  # atomic: a crash never leaves a half-written checkpoint


def load_checkpoint(run_dir: Path, case_id: str) -> dict | None:
    p = checkpoint_path(run_dir, case_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
