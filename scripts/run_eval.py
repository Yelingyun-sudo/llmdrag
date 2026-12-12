#!/usr/bin/env python
"""Run the one-shot offline VLM drag evaluation on the stride-100 subset.

Resume-safe: each episode's full record is cached in
results/<model>/<prompt>-oneshot/raw/epXXXX.json; re-running skips episodes
already scored (status ok/refused) and retries previous API errors.

Usage:
    cd /opt/paper/vlm-drag-eval
    /opt/paper/showui-pi/.venv/bin/python scripts/run_eval.py \
        --model deepseek-v4.1-flash --prompt basic

    # 冒烟测试（不调 API，用 mock 回复走通全链路）:
    ... --mock

Key resolution: config/models.yaml 里模型的 api_key（把 sk-xxxxxxxxxxx 换成真 key）
或 api_key_env 指定的环境变量。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_drag_eval import data, episode, report
from vlm_drag_eval.config import load_eval_config, load_models_config, resolve_api_key

DOMAIN_SHORT = {"captcha": "captcha", "desktop": "desktop", "premiere": "prem",
                "powerpoint": "ppt", "handwriting": "hand"}


def _fmt_dur(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


class Tee:
    """Duplicate stdout to the console AND a log file (append across resumes)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8", buffering=1)
        self.file.write(f"\n===== session {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        if not self.file.closed:
            self.file.write(data)

    def flush(self):
        self.stdout.flush()
        if not self.file.closed:
            self.file.flush()

    def close(self):
        # detach from sys.stdout FIRST, then close the file — otherwise the
        # interpreter's shutdown flush hits a closed file
        if sys.stdout is self:
            sys.stdout = self.stdout
        if not self.file.closed:
            self.file.flush()
            self.file.close()


class Progress:
    """Running tally for the live console panel."""

    def __init__(self, total: int):
        self.total = total
        self.t0 = time.time()
        self.dom: dict[str, list[int]] = {}   # domain -> [attempted, scored, success]
        self.modes: dict[str, int] = {}
        self.fresh_secs = 0.0
        self.n_fresh = 0
        self.n_cached = 0
        self.n_api_err = 0

    def add(self, rec: dict, cached: bool) -> None:
        d = rec.get("domain", "?")
        self.dom.setdefault(d, [0, 0, 0])
        self.dom[d][0] += 1
        if rec.get("endpoint_err_px") is not None:
            self.dom[d][1] += 1
            if rec.get("success"):
                self.dom[d][2] += 1
        if rec.get("status") == "api_error":
            self.modes["api_error"] = self.modes.get("api_error", 0) + 1
            self.n_api_err += 1
            return
        if cached:
            self.n_cached += 1
        else:
            self.fresh_secs += rec.get("elapsed_s") or 0.0
            self.n_fresh += 1
        if rec.get("status") == "refused":
            m = "refusal"
        elif rec.get("endpoint_err_px") is None:
            m = rec.get("failure_mode") or "parse_failure"
        elif rec.get("success"):
            m = "success"
        else:
            m = rec.get("failure_mode") or "endpoint_miss"
        self.modes[m] = self.modes.get(m, 0) + 1

    def status_line(self, done: int) -> str:
        att = sum(v[0] for v in self.dom.values())
        scd = sum(v[1] for v in self.dom.values())
        suc = sum(v[2] for v in self.dom.values())
        sr = f"{100 * suc / scd:.1f}%" if scd else "n/a"
        dom_parts = " ".join(
            f"{DOMAIN_SHORT.get(d, d[:6])} {v[2]}/{v[1]}" for d, v in self.dom.items()
        )
        extra = " ".join(
            f"{k}:{v}" for k, v in self.modes.items()
            if k not in ("success",) and v
        )
        elapsed = time.time() - self.t0
        if self.n_fresh:
            eta = (self.fresh_secs / self.n_fresh) * (self.total - done)
            eta_s = _fmt_dur(eta)
        else:
            eta_s = "--:--"
        bits = [
            f"-- [{done}/{self.total}]",
            f"elapsed {_fmt_dur(elapsed)}",
            f"ETA {eta_s}",
            f"SR {suc}/{scd}={sr}",
            dom_parts,
        ]
        if extra:
            bits.append(extra)
        if self.n_cached:
            bits.append(f"cached {self.n_cached}")
        return "  " + " | ".join(bits)


def mock_reply_for(ep_meta: dict) -> str:
    """GT-based fake reply with noise — end-to-end local test without an API."""
    sx, sy = ep_meta["gt_start"]
    ex, ey = ep_meta["gt_end"]
    return json.dumps({
        "action": "drag",
        "points": [[sx + 3, sy - 2], [(sx + ex) / 2 + 5, (sy + ey) / 2],
                   [ex + 4, ey - 3]],
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in config/models.yaml")
    ap.add_argument("--prompt", default=None, choices=["basic", "cot"])
    ap.add_argument("--eval_config", default="config/eval.yaml")
    ap.add_argument("--models_config", default="config/models.yaml")
    ap.add_argument("--output_root", default="results")
    ap.add_argument("--domains", nargs="*", default=None,
                    help="subset of domains to run")
    ap.add_argument("--limit", type=int, default=None,
                    help="only first N selected episodes (smoke runs)")
    ap.add_argument("--overwrite", action="store_true",
                    help="ignore cached records and re-run everything")
    ap.add_argument("--no_overlays", action="store_true")
    ap.add_argument("--progress_every", type=int, default=5,
                    help="print the running status line every N episodes")
    ap.add_argument("--mock", action="store_true",
                    help="no API calls; GT+noise mock replies (pipeline test)")
    args = ap.parse_args()

    cfg = load_eval_config(args.eval_config)
    models = load_models_config(args.models_config)
    if args.model not in models:
        sys.exit(f"model '{args.model}' not in {args.models_config} "
                 f"(available: {sorted(models)})")
    model_entry = models[args.model]

    prompt = args.prompt or cfg["eval"].get("prompt", "basic")
    eval_cfg = dict(cfg["eval"])
    eval_cfg["prompt"] = prompt

    api_key = None
    if not args.mock:
        api_key = resolve_api_key(model_entry)
        if not api_key or str(api_key).startswith("sk-xxx"):
            sys.exit(
                f"API key for '{args.model}' is not set. Either replace the "
                f"api_key placeholder in {args.models_config} or export "
                f"{model_entry.get('api_key_env', 'the env var')}."
            )

    subset_root = Path(cfg["data"]["subset_root"])
    meta = data.load_meta(subset_root)
    first_frames = data.load_first_frames(subset_root)
    episodes_meta = {int(k): v for k, v in meta["episodes"].items()}

    eps = sorted(episodes_meta)
    if args.domains:
        keep = set(args.domains)
        eps = [e for e in eps if episodes_meta[e]["domain"] in keep]
    if args.limit:
        eps = eps[: args.limit]

    run_tag = f"{prompt}-oneshot" if not args.mock else f"mock-{prompt}-oneshot"
    results_dir = Path(args.output_root) / args.model / run_tag
    results_dir.mkdir(parents=True, exist_ok=True)

    # console + file 双路输出：前台直接跑，日志自动落在本次结果目录里
    tee = Tee(results_dir / "run.log")
    sys.stdout = tee
    print(f"Episodes to run: {len(eps)}  model={args.model}  prompt={prompt}  "
          f"mock={args.mock}")
    print(f"Logging to console + {results_dir / 'run.log'}")

    records: list[dict] = []
    prog = Progress(len(eps))
    for i, ep in enumerate(eps, 1):
        ep_meta = dict(episodes_meta[ep])
        ep_meta["episode_index"] = ep
        first = first_frames.get(ep)
        if first is None:
            print(f"  [skip] ep{ep:04d}: no frame-0 row in subset store")
            continue

        rpath = episode.record_path(results_dir, ep)
        rec, cached = None, False
        if not args.overwrite:
            done = episode.load_done(rpath)
            if done is not None:
                rec, cached = done, True

        if rec is None:
            rec = episode.run_episode(
                model_entry, api_key, eval_cfg, ep_meta, first, results_dir,
                mock_reply=mock_reply_for(ep_meta) if args.mock else None,
            )
        records.append(rec)
        prog.add(rec, cached)

        # live per-episode line
        if rec["status"] == "api_error":
            print(f"  [{i:3d}/{len(eps)}] ep{ep:04d} [{rec['domain']:<11}] "
                  f"API ERROR (will retry on next run): {rec['error'][:90]}",
                  flush=True)
        else:
            err = rec.get("endpoint_err_px")
            err_s = f"{err:7.1f}px" if err is not None else "   n/a "
            mode = rec.get("failure_mode") or (
                "success" if rec.get("success") else "endpoint_miss")
            tag = "cached " if cached else ""
            print(f"  [{i:3d}/{len(eps)}] ep{ep:04d} [{rec['domain']:<11}] "
                  f"{tag}{'OK ' if rec['success'] else 'FAIL'} err={err_s} "
                  f"mode={mode} "
                  f"({rec.get('latency_s', 0):.1f}s)", flush=True)

        if rec["status"] == "ok" and not cached and not args.no_overlays:
            report.write_overlay(results_dir, rec, first)

        if i % args.progress_every == 0:
            print(prog.status_line(i), flush=True)

    if len(eps) % args.progress_every != 0:
        print(prog.status_line(len(eps)), flush=True)

    summary = report.write_summary(
        results_dir, records, eval_cfg, args.model,
        extra={"mock": args.mock, "n_cached": prog.n_cached,
               "n_api_error": prog.n_api_err},
    )
    print("\n" + report.render_markdown(summary))
    print(f"Results in {results_dir}/")
    tee.close()


if __name__ == "__main__":
    main()
