"""Creative inspection with Gemini vision, cached on disk.

`describe_media(path)` sends the real image/video bytes to Gemini once and
stores a structured description (timeline with mm:ss, verbatim on-screen
text, people/objects/background, offers, CTA) in code/cache/media/. Every case
that uses the same file reuses it, so 500 cases cost ~80 vision calls total.

`ask_media(path, question)` is a targeted follow-up (also cached) for when the
agent needs one specific detail the general description does not cover.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from google.genai import types

from . import config, llm

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()

MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".mp4": "video/mp4", ".mov": "video/quicktime"}

DESCRIBE_PROMPT = """You are auditing an advertising creative for a media buyer. Describe exactly what a viewer sees and hears.
Return JSON with these keys:
- "media_type": "image" | "video" | "carousel"
- "duration_s": number or null
- "summary": 2-3 sentences
- "timeline": for video, consecutive shots covering the whole video: [{"start":"mm:ss","end":"mm:ss","visual":"...","on_screen_text":"verbatim or null","audio":"voiceover/dialogue verbatim if audible, music/sfx otherwise"}]; for images/carousels one entry per image with start/end null
- "visible_text": every piece of text visible anywhere, verbatim (headline, captions, prices, legal, buttons, app UI)
- "people": who appears and what they do; "objects": key products/props; "background": setting
- "product_first_shown": "mm:ss" or null; "app_or_ui_first_shown": "mm:ss" or null; "cta_first_shown": "mm:ss" or null
- "offers_and_claims": offers, prices, discounts, incentives, guarantees, delivery promises
- "names_places_brands": store names, city/location names, brand names, model names
- "notable_for_testing": details a marketer might change or test (opening shot, late product reveal, cluttered offer, mismatched language, etc.)
Use timestamps measured from the start of the file. Be precise and do not invent details you cannot see or hear."""


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def split_paths(media_path: str) -> list[str]:
    return [p.strip() for p in (media_path or "").splitlines() if p.strip()]


def _parts_for(paths: list[str]) -> list[types.Part]:
    parts = []
    for rel in paths:
        p = config.DATASET_DIR / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        mime = MIME.get(p.suffix.lower(), "application/octet-stream")
        part = types.Part.from_bytes(data=p.read_bytes(), mime_type=mime)
        if mime.startswith("video/"):
            part.video_metadata = types.VideoMetadata(fps=1)  # 1 frame/s: enough for mm:ss, half the tokens of 2 fps
        parts.append(part)
    return parts


def _video_duration(rel: str) -> float | None:
    try:
        import cv2
        v = cv2.VideoCapture(str(config.DATASET_DIR / rel))
        fps = v.get(cv2.CAP_PROP_FPS) or 0
        n = v.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        v.release()
        return round(n / fps, 2) if fps else None
    except Exception:
        return None


def _cache_file(key: str) -> Path:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return config.MEDIA_CACHE_DIR / f"{h}.json"


def _run(paths: list[str], prompt: str, tracker, case_id, purpose) -> dict:
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.2,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    durations = {p: _video_duration(p) for p in paths if p.lower().endswith((".mp4", ".mov"))}
    hint = f"\nMeasured video duration(s) in seconds: {durations}" if durations else ""
    contents = [types.Content(role="user", parts=_parts_for(paths) + [types.Part.from_text(text=prompt + hint)])]
    resp = llm.generate(model=config.media_model(), contents=contents, cfg=cfg, tracker=tracker,
                        case_id=case_id, purpose=purpose)
    text = resp.text or "{}"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = {"raw_description": text}
    if durations:
        data["measured_duration_s"] = durations
    return data


def describe_media(media_path: str, tracker=None, case_id=None) -> dict:
    paths = split_paths(media_path)
    if not paths:
        return {"media_type": "none", "summary": "Text-only ad: no image or video attached."}
    key = "describe|" + "|".join(paths)
    cf = _cache_file(key)
    with _lock_for(key):
        if cf.exists():
            return json.loads(cf.read_text(encoding="utf-8"))["description"]
        t0 = time.time()
        desc = _run(paths, DESCRIBE_PROMPT, tracker, case_id, "media_describe")
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"key": key, "model": config.media_model(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "seconds": round(time.time() - t0, 1), "description": desc}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
        return desc


def ask_media(media_path: str, question: str, tracker=None, case_id=None) -> dict:
    paths = split_paths(media_path)
    if not paths:
        return {"answer": "Text-only ad: no image or video attached."}
    key = "ask|" + "|".join(paths) + "|" + question.strip().lower()
    cf = _cache_file(key)
    with _lock_for(key):
        if cf.exists():
            return json.loads(cf.read_text(encoding="utf-8"))["description"]
        prompt = ("Answer this question about the attached advertising creative precisely, citing mm:ss timestamps "
                  "(from the start of the file), verbatim text, or image details. Return JSON "
                  '{"answer": "...", "evidence": [{"timestamp_or_location": "...", "detail": "..."}]}.\nQuestion: ' + question)
        ans = _run(paths, prompt, tracker, case_id, "media_question")
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"key": key, "model": config.media_model(), "description": ans}, ensure_ascii=False, indent=1), encoding="utf-8")
        return ans
