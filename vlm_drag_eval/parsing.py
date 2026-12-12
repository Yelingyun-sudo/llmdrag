"""Robust action parsing: JSON extraction, schema validation, refusal detection,
and coordinate mapping from the sent image space into the 1920x1080 action space.
"""

from __future__ import annotations

import ast
import json
import math
import re

_PAIR_BRACKET = re.compile(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]")
_PAIR_PAREN = re.compile(r"\(\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\)")
_REFUSAL = re.compile(
    r"(i can(?:'|no)t|cannot|can not|unable to|not able to|won't|will not|"
    r"i'm sorry|sorry, but|i apologize|refuse|against my|safety policy)",
    re.IGNORECASE,
)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _candidate_json_strings(text: str):
    """Yield plausible JSON substrings, most-likely first."""
    fenced = _FENCE.findall(text)
    for f in fenced:
        yield f.strip()
    # balanced-brace scan from every '{'
    for start in range(len(text)):
        if text[start] != "{":
            continue
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        yield text[start : i + 1]
                        break


def _load_obj(s: str) -> dict | None:
    for loader in (json.loads, ast.literal_eval):
        try:
            obj = loader(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            continue
    return None


def _points_from_pairs(text: str) -> list[list[float]]:
    pts = [[float(a), float(b)] for a, b in _PAIR_BRACKET.findall(text)]
    if len(pts) < 2:
        pts = [[float(a), float(b)] for a, b in _PAIR_PAREN.findall(text)]
    return pts


def _extract_points(obj: dict) -> list[list[float]] | None:
    """Pull a point list out of a parsed object, accepting common schema variants."""
    if not isinstance(obj, dict):
        return None
    for key in ("points", "trajectory", "waypoints", "path", "coordinates"):
        v = obj.get(key)
        if isinstance(v, list) and v and _is_pt(v[0]):
            return [list(map(float, p)) for p in v if _is_pt(p)]
    start, end = obj.get("start"), obj.get("end")
    if _is_pt(start) and _is_pt(end):
        return [list(map(float, start)), list(map(float, end))]
    for key in ("drag", "action_points", "positions"):
        v = obj.get(key)
        if isinstance(v, list) and v and _is_pt(v[0]):
            return [list(map(float, p)) for p in v if _is_pt(p)]
    return None


def _is_pt(v) -> bool:
    return (
        isinstance(v, (list, tuple)) and len(v) == 2
        and all(isinstance(c, (int, float)) and math.isfinite(float(c)) for c in v)
    )


def parse_action(raw_text: str, sent_w: int, sent_h: int,
                 action_w: float, action_h: float) -> dict:
    """Parse a model reply into an action record.

    Returns a dict with:
      ok              bool — >=2 valid points extracted
      points          [[x, y], ...] in ACTION space (clipped), or []
      action          the declared action name (usually "drag") or None
      failure_mode    None | "refusal" | "parse_failure" | "invalid_action" | "wrong_primitive"
      loose_parse     True if points came from the regex fallback (not JSON)
      clipped         True if any coordinate was outside the screen and got clipped
    """
    rec = {
        "ok": False, "points": [], "action": None, "failure_mode": "parse_failure",
        "loose_parse": False, "clipped": False, "raw": raw_text,
    }
    text = (raw_text or "").strip()
    if not text:
        return rec

    obj, loose = None, False
    for cand in _candidate_json_strings(text):
        obj = _load_obj(cand)
        if obj is not None:
            break
    if obj is None:  # regex fallback for e.g. drag(1327,542)->(1556,542) prose
        loose_pts = _points_from_pairs(text)
        if len(loose_pts) >= 2:
            loose = True
            pts = loose_pts
            declared = "drag" if "drag" in text.lower() else None
        else:
            pts, declared = None, None
    else:
        declared = obj.get("action")
        pts = _extract_points(obj)

    if declared and str(declared).lower() in {"refuse", "none", "reject"}:
        rec["failure_mode"] = "refusal"
        return rec

    if not pts:
        rec["failure_mode"] = "refusal" if _REFUSAL.search(text) else "parse_failure"
        return rec

    sx, sy = action_w / sent_w, action_h / sent_h
    mapped, clipped = [], False
    for x, y in pts:
        mx, my = x * sx, y * sy
        cx = min(max(mx, 0.0), action_w)
        cy = min(max(my, 0.0), action_h)
        if (cx, cy) != (mx, my):
            clipped = True
        mapped.append([round(cx, 1), round(cy, 1)])

    rec.update({
        "ok": len(mapped) >= 2,
        "points": mapped,
        "action": declared,
        "loose_parse": loose,
        "clipped": clipped,
        "failure_mode": None if len(mapped) >= 2 else "invalid_action",
    })
    if declared and str(declared).lower() not in {"drag", "draganddrop", "drag_and_drop"} \
            and rec["ok"]:
        # parsed fine but chose a wrong primitive (e.g. click) — keep points for
        # diagnostics, flag the mode; scoring still uses the endpoint.
        rec["failure_mode"] = "wrong_primitive"
    return rec
