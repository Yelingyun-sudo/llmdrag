"""Distance metrics and per-domain aggregation.

Scoring protocol mirrors the paper's offline evaluation for language-action
baselines and the ShowUI-pi reproduction (eval_dex.py): a task succeeds when
the predicted drag ENDPOINT lands within ``threshold_px`` (20 px) of the
ground-truth endpoint, both in the 1920x1080 action space.
"""

from __future__ import annotations

import math
import statistics


def dist(p, q) -> float:
    return math.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1]))


def point_to_polyline(p, poly) -> float:
    """Min distance from point p to the polyline through `poly` points."""
    if not poly:
        return float("inf")
    best = min(dist(p, v) for v in poly)
    for a, b in zip(poly, poly[1:]):
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        px, py = float(p[0]), float(p[1])
        dx, dy = bx - ax, by - ay
        if dx == 0 and dy == 0:
            continue
        t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))
        best = min(best, math.hypot(px - (ax + t * dx), py - (ay + t * dy)))
    return best


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    k = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return round(s[k], 2)


def aggregate(records: list[dict]) -> dict:
    """Aggregate a list of episode records (as written by episode.run_episode)."""
    scored = [r for r in records if r.get("status") == "ok"]
    n = len(records)
    by_domain: dict[str, list[dict]] = {}
    for r in records:
        by_domain.setdefault(r.get("domain", "?"), []).append(r)

    def stats(rs: list[dict]) -> dict:
        # episodes whose action actually parsed (refusals / parse failures have
        # endpoint_err_px=None and are excluded from Acc% and error statistics,
        # but still counted in n and in failure_modes)
        scored = [r for r in rs if r.get("endpoint_err_px") is not None]
        errs = [r["endpoint_err_px"] for r in scored]
        serrs = [r["start_err_px"] for r in scored if r.get("start_err_px") is not None]
        lats = [r["latency_s"] for r in rs if r.get("latency_s") is not None]
        modes = {}
        for r in rs:
            if r.get("status") == "refused":
                m = "refusal"
            elif r.get("endpoint_err_px") is None:
                m = r.get("failure_mode") or "parse_failure"
            else:
                m = "success" if r.get("success") else (
                    r.get("failure_mode") or "endpoint_miss")
            modes[m] = modes.get(m, 0) + 1
        return {
            "n": len(rs),
            "n_ok": len(scored),
            "success": sum(1 for r in scored if r["success"]),
            "success_rate": round(100 * sum(1 for r in scored if r["success"]) / len(scored), 2) if scored else None,
            "err_mean": round(statistics.fmean(errs), 2) if errs else None,
            "err_median": round(statistics.median(errs), 2) if errs else None,
            "err_p90": _pct(errs, 0.9),
            "start_err_mean": round(statistics.fmean(serrs), 2) if serrs else None,
            "avg_latency_s": round(statistics.fmean(lats), 2) if lats else None,
            "failure_modes": modes,
        }

    return {
        "overall": stats(records),
        "per_domain": {d: stats(rs) for d, rs in sorted(by_domain.items())},
        "n_scored": len(scored),
        "n_records": n,
    }
