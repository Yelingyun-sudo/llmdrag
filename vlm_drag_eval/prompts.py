"""Prompt templates. The screenshot is attached by the episode runner as an
image part; these functions only produce the text parts.

All templates state the sent image resolution explicitly and require a strict
JSON action schema, so every model — agent-tuned or not — gets the same
instructions (paper baselines each used their own native action format; we use
one unified schema for a controlled comparison, noted in the report).
"""

from __future__ import annotations

BASIC_SYSTEM = """You are a GUI agent controlling a mouse. The screen resolution is {W}x{H} pixels.

Complete the user's drag task on the provided screenshot.

Respond with ONLY one JSON object and nothing else, in exactly this schema:
{{"action": "drag", "points": [[x1, y1], [x2, y2], ...]}}

Rules:
- points[0] is where the mouse button is pressed down; the LAST point is where it is released.
- Use at least 2 points. For a straight drag, exactly 2 points. For a curved path (e.g. rotating an element by its handle, drawing a shape), add intermediate points tracing the curve.
- Coordinates are absolute pixel positions in the provided screenshot: 0 <= x < {W}, 0 <= y < {H}.
- Output the JSON object only. No explanations, no markdown, no code fences."""

COT_SYSTEM = """You are a GUI agent controlling a mouse. The screen resolution is {W}x{H} pixels.

Complete the user's drag task on the provided screenshot.

Respond with ONLY one JSON object and nothing else, in exactly this schema:
{{"reasoning": "...", "action": "drag", "points": [[x1, y1], [x2, y2], ...]}}

Rules:
- "reasoning": 1-3 short sentences identifying (1) the element to drag and where it is, and (2) where it must be dragged to.
- points[0] is where the mouse button is pressed down; the LAST point is where it is released.
- Use at least 2 points. For a straight drag, exactly 2 points. For a curved path (e.g. rotation, drawing), add intermediate points tracing the curve.
- Coordinates are absolute pixel positions in the provided screenshot: 0 <= x < {W}, 0 <= y < {H}.
- Output the JSON object only. No extra text, no markdown, no code fences."""

CORRECTIVE_USER = """Your previous reply could not be parsed as the required action JSON. It was:

{raw}

Reply again with ONLY one JSON object in exactly this schema (no other text):
{{"action": "drag", "points": [[x1, y1], [x2, y2], ...]}}
where points[0] is the mouse-down position and the last point is the mouse-up position, in absolute pixels of the screenshot (0 <= x < {W}, 0 <= y < {H})."""

TEMPLATES = {"basic": BASIC_SYSTEM, "cot": COT_SYSTEM}


def build_system(template: str, width: int, height: int) -> str:
    try:
        sys_tmpl = TEMPLATES[template]
    except KeyError:
        raise ValueError(
            f"unknown prompt template '{template}' (available: {list(TEMPLATES)})"
        )
    return sys_tmpl.format(W=width, H=height)


def build_user_text(task: str) -> str:
    return f"Task: {task}\nPerform this drag task now. Respond with the JSON action only."


def build_corrective_text(raw_reply: str, width: int, height: int) -> str:
    snippet = raw_reply.strip()
    if len(snippet) > 1500:
        snippet = snippet[:1500] + " ..."
    return CORRECTIVE_USER.format(raw=snippet, W=width, H=height)
