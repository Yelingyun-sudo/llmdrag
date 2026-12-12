"""Result writing: per-run summary (json + markdown, Table-1 style) and
per-episode overlay PNGs (GT trajectory blue / GT endpoint green circle /
prediction red — same visual language as the ShowUI-pi demo scripts).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from .metrics import aggregate


def write_summary(results_dir: Path, records: list[dict], eval_cfg: dict,
                  model_name: str, extra: dict | None = None) -> dict:
    summary = aggregate(records)
    summary.update({
        "model": model_name,
        "prompt": eval_cfg.get("prompt", "basic"),
        "protocol": "oneshot",
        "threshold_px": eval_cfg.get("threshold_px", 20.0),
    })
    if extra:
        summary.update(extra)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    return summary


def _fmt(v, suffix=""):
    return "-" if v is None else f"{v}{suffix}"


def render_markdown(summary: dict) -> str:
    lines = [
        f"# {summary.get('model')} - one-shot offline eval "
        f"(threshold {summary.get('threshold_px')} px)",
        "",
        "| Domain | n | Success@20px | Acc% | Err mean | Err median | Start err | "
        "Latency s | Failure modes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d, s in summary.get("per_domain", {}).items():
        modes = ", ".join(f"{k}:{v}" for k, v in s.get("failure_modes", {}).items())
        lines.append(
            f"| {d} | {s['n']} | {s['success']}/{s['n_ok']} | {_fmt(s['success_rate'], '%')} "
            f"| {_fmt(s['err_mean'], ' px')} | {_fmt(s['err_median'], ' px')} "
            f"| {_fmt(s['start_err_mean'], ' px')} | {_fmt(s['avg_latency_s'])} | {modes} |"
        )
    o = summary.get("overall", {})
    modes = ", ".join(f"{k}:{v}" for k, v in o.get("failure_modes", {}).items())
    lines.append(
        f"| **Overall** | {o['n']} | {o['success']}/{o['n_ok']} "
        f"| **{_fmt(o['success_rate'], '%')}** | {_fmt(o['err_mean'], ' px')} "
        f"| {_fmt(o['err_median'], ' px')} | {_fmt(o['start_err_mean'], ' px')} "
        f"| {_fmt(o['avg_latency_s'])} | {modes} |"
    )
    lines += [
        "",
        f"`n_ok` = episodes with a parsed action (refusals/parse failures excluded "
        f"from Acc% but included in n).",
        "",
    ]
    return "\n".join(lines)


def write_overlay(results_dir: Path, rec: dict, first_frame: dict) -> None:
    """Draw GT trajectory + endpoint and the prediction on the initial frame."""
    from PIL import Image, ImageDraw

    odir = results_dir / "overlays"
    odir.mkdir(parents=True, exist_ok=True)
    img = Image.open(io.BytesIO(first_frame["image_bytes"])).convert("RGB")
    draw = ImageDraw.Draw(img)
    W, H = img.size

    def px(p):  # action space -> image px (stored images are already 1920x1080)
        sx, sy = W / 1920.0, H / 1080.0
        return p[0] * sx, p[1] * sy

    # GT polyline (blue) + endpoint (green)
    gt_poly = [(a[1], a[2]) for a in rec.get("gt_actions", [])]
    if len(gt_poly) >= 2:
        draw.line([px(p) for p in gt_poly], fill=(0, 120, 255), width=3)
    for p in gt_poly:
        x, y = px(p)
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, 120, 255))
    ex, ey = px(rec["gt_end"])
    draw.ellipse([ex - 12, ey - 12, ex + 12, ey + 12], outline=(0, 255, 0), width=3)

    # prediction (red)
    pts = rec.get("pred_points") or []
    if len(pts) >= 2:
        draw.line([px(p) for p in pts], fill=(255, 0, 0), width=3)
    if pts:
        for p in pts:
            x, y = px(p)
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 0, 0))
        x, y = px(pts[-1])
        draw.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(255, 0, 0), width=3)

    status = (
        f"SUCCESS" if rec.get("success")
        else f"FAIL ({rec.get('failure_mode') or 'endpoint_miss'})"
    )
    err = rec.get("endpoint_err_px")
    draw.text((10, 8), f"ep{rec['episode_index']:04d} [{rec['domain']}] {status}"
              + (f"  err={err:.0f}px" if err is not None else ""), fill=(255, 255, 0))
    draw.text((10, 26), f"task: {rec['task'][:90]}", fill=(255, 255, 0))
    img.save(odir / f"ep{rec['episode_index']:04d}.png")
