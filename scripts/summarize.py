#!/usr/bin/env python
"""Cross-model comparison table over finished runs, optionally adding the
ShowUI-pi same-subset run as a reference row (paper Table-1 style).

Usage:
    cd /opt/paper/vlm-drag-eval
    /opt/paper/showui-pi/.venv/bin/python scripts/summarize.py \
        [--results_dir results] [--model NAME ...]
        [--showui_glob '/opt/paper/showui-pi/outputs/eval_dex_subset/*/per_episode.json']
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_drag_eval.metrics import aggregate

DOMAIN_ORDER = ["desktop", "powerpoint", "premiere", "captcha", "handwriting"]


def collect(results_dir: Path) -> list[dict]:
    rows = []
    for summary in sorted(results_dir.glob("*/*/summary.json")):
        s = json.loads(summary.read_text(encoding="utf-8"))
        rows.append({
            "name": f"{s.get('model')} [{s.get('prompt')}]"
            + (" (MOCK)" if s.get("mock") else ""),
            "summary": s,
        })
    return rows


def showui_rows(pattern: str) -> list[dict]:
    """Aggregate ShowUI-pi per-episode results (eval_dex_lite/eval_dex output
    format: [{"episode_index", "endpoint_success", "endpoint_success_best", ...}])
    onto the domains defined in our subset meta."""
    rows = []
    for path in sorted(glob.glob(pattern)):
        per = json.loads(Path(path).read_text(encoding="utf-8"))
        if not per:
            continue
        recs = []
        for r in per:
            recs.append({
                "domain": r.get("domain", "?"),
                "status": "ok",
                "success": bool(r.get("endpoint_success_best",
                                      r.get("success_best",
                                            r.get("endpoint_success", False)))),
                # showui per-episode records store best_err_px (= min distance
                # over steps to the GT endpoint); map it so err stats work
                "endpoint_err_px": r.get("best_err_px", r.get("endpoint_error_px_best")),
            })
        agg = aggregate(recs)
        tag = Path(path).parent.name
        rows.append({"name": f"ShowUI-pi [{tag}] (best-step)", "summary": agg})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--showui_glob", default=None,
                    help="glob of ShowUI-pi per_episode.json files to include as reference rows")
    args = ap.parse_args()

    rows = collect(Path(args.results_dir))
    if args.showui_glob:
        rows += showui_rows(args.showui_glob)
    if not rows:
        sys.exit(f"no summary.json found under {args.results_dir}")

    # markdown table, one row per run, columns = domains + overall
    domains = [d for d in DOMAIN_ORDER
               if any(d in r["summary"].get("per_domain", {}) for r in rows)]
    lines = [
        "# Cross-model comparison - one-shot offline, Endpoint Acc @20px (%)",
        "",
        "| Method | " + " | ".join(d.capitalize() for d in domains)
        + " | **Overall** | Err mean (px) | n |",
        "|---" * (len(domains) + 4) + "|",
    ]
    csv_rows = []
    for r in rows:
        s = r["summary"]
        pd_ = s.get("per_domain", {})
        cells = []
        for d in domains:
            cells.append(_fmt(pd_.get(d, {}).get("success_rate")))
        o = s.get("overall", {})
        lines.append(
            f"| {r['name']} | " + " | ".join(cells)
            + f" | **{_fmt(o.get('success_rate'))}** | {_fmt(o.get('err_mean'))} "
            f"| {o.get('n')} |"
        )
        csv_rows.append({
            "method": r["name"],
            **{d: pd_.get(d, {}).get("success_rate") for d in domains},
            "overall": o.get("success_rate"),
            "err_mean_px": o.get("err_mean"),
            "err_median_px": o.get("err_median"),
            "n": o.get("n"),
        })

    out_md = Path(args.results_dir) / "compare.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_csv = Path(args.results_dir) / "compare.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    print("\n".join(lines))
    print(f"\nWrote {out_md} and {out_csv}")


def _fmt(v):
    return "-" if v is None else f"{v}"


if __name__ == "__main__":
    main()
