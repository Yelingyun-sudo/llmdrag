"""One-shot offline evaluation of a single episode (paper's protocol for
language-action baselines: initial screenshot + instruction -> ONE complete
drag action; only its endpoint is scored against the GT endpoint @ 20 px).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import parsing, prompts, providers
from .metrics import dist, point_to_polyline


def record_path(out_dir: Path, ep: int) -> Path:
    return out_dir / "raw" / f"ep{ep:04d}.json"


def load_done(path: Path) -> dict | None:
    """A record is resume-safe when it was fully scored (status ok) or when it
    reached a legitimate terminal outcome (refusal / invalid). API errors are
    re-run instead."""
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return rec if rec.get("status") in {"ok", "refused"} else None


def _score(parsed: dict, meta_ep: dict, eval_cfg: dict) -> dict:
    thr = float(eval_cfg.get("threshold_px", 20.0))
    gt_start, gt_end = meta_ep["gt_start"], meta_ep["gt_end"]
    gt_poly = [[a[1], a[2]] for a in meta_ep.get("gt_actions", [])]

    if not parsed["ok"]:
        return {
            "success": False,
            "endpoint_err_px": None,
            "start_err_px": None,
            "pred_start": None,
            "pred_end": None,
            "pred_path_ate_px": None,
        }

    pts = parsed["points"]
    pred_start, pred_end = pts[0], pts[-1]
    ate = (
        round(sum(point_to_polyline(p, gt_poly) for p in pts) / len(pts), 2)
        if gt_poly else None
    )
    end_err = dist(pred_end, gt_end)
    start_err = dist(pred_start, gt_start)
    return {
        "success": bool(end_err <= thr),
        "endpoint_err_px": round(end_err, 2),
        "start_err_px": round(start_err, 2),
        "pred_start": pred_start,
        "pred_end": pred_end,
        "pred_path_ate_px": ate,
    }


def run_episode(
    model_entry: dict,
    api_key: str | None,
    eval_cfg: dict,
    ep_meta: dict,
    first_frame: dict,
    out_dir: Path,
    mock_reply: str | None = None,
) -> dict:
    """Evaluate one episode; writes raw/ep{XXXX}.json and returns the record."""
    ep = ep_meta["episode_index"]
    out = {
        "episode_index": ep,
        "domain": ep_meta["domain"],
        "task": ep_meta["task"],
        "gt_start": ep_meta["gt_start"],
        "gt_end": ep_meta["gt_end"],
        "gt_actions": ep_meta.get("gt_actions", []),
        "model": model_entry.get("model"),
        "prompt": eval_cfg.get("prompt", "basic"),
        "protocol": "oneshot",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    png = first_frame["image_bytes"]
    max_edge = eval_cfg.get("max_image_edge")
    b64, sent_w, sent_h = (
        providers.encode_image(png, max_edge) if mock_reply is None
        else (None, 1920, 1080)
    )
    out["sent_image"] = {"w": sent_w, "h": sent_h, "resized": bool(max_edge)}

    system = prompts.build_system(eval_cfg.get("prompt", "basic"), sent_w, sent_h)
    user_text = prompts.build_user_text(ep_meta["task"])
    image_part = {"type": "image", "b64": b64, "mime": "image/png",
                  "w": sent_w, "h": sent_h} if b64 else None
    user_content = ([image_part] if image_part else []) + [
        {"type": "text", "text": user_text}
    ]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]

    t0 = time.time()
    if mock_reply is not None:
        reply_text, usage, latency = mock_reply, {"mock": True}, 0.0
    else:
        try:
            resp = providers.chat(
                model_entry, messages, api_key,
                request_interval_s=float(eval_cfg.get("request_interval_s", 0.5)),
            )
        except providers.APIFailure as e:
            out.update({"status": "api_error", "error": str(e)[:800],
                        "elapsed_s": round(time.time() - t0, 1)})
            _write(record_path(out_dir, ep), out)
            return out
        reply_text, usage, latency = resp["text"], resp["usage"], resp["latency_s"]

    parsed = parsing.parse_action(
        reply_text, sent_w, sent_h,
        eval_cfg.get("action_w", 1920.0), eval_cfg.get("action_h", 1080.0),
    )

    # one corrective retry when the model tried but failed the format
    n_retries = int(eval_cfg.get("max_corrective_retries", 1))
    corrective_used = 0
    while (not parsed["ok"]) and parsed["failure_mode"] == "parse_failure" \
            and corrective_used < n_retries and mock_reply is None:
        messages = messages + [
            {"role": "assistant", "content": reply_text},
            {"role": "user", "content": prompts.build_corrective_text(
                reply_text, sent_w, sent_h)},
        ]
        resp = providers.chat(
            model_entry, messages, api_key,
            request_interval_s=float(eval_cfg.get("request_interval_s", 0.5)),
        )
        reply_text = resp["text"]
        usage = resp["usage"]
        parsed = parsing.parse_action(
            reply_text, sent_w, sent_h,
            eval_cfg.get("action_w", 1920.0), eval_cfg.get("action_h", 1080.0),
        )
        corrective_used += 1

    if parsed["failure_mode"] == "refusal":
        out.update({
            "status": "refused", "success": False,
            "endpoint_err_px": None, "start_err_px": None,
            "failure_mode": "refusal",
            "raw_reply": parsed["raw"][:4000],
            "latency_s": latency, "usage": usage,
            "corrective_retries": corrective_used,
            "elapsed_s": round(time.time() - t0, 1),
        })
        _write(record_path(out_dir, ep), out)
        return out

    scored = _score(parsed, ep_meta, eval_cfg)
    out.update({
        "status": "ok",
        "failure_mode": None if scored["success"] else parsed["failure_mode"],
        **scored,
        "pred_points": parsed["points"] if parsed["ok"] else [],
        "action_declared": parsed["action"],
        "loose_parse": parsed["loose_parse"],
        "clipped": parsed["clipped"],
        "raw_reply": parsed["raw"][:4000],
        "latency_s": latency,
        "usage": usage,
        "corrective_retries": corrective_used,
        "elapsed_s": round(time.time() - t0, 1),
    })
    _write(record_path(out_dir, ep), out)
    return out


def _write(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
