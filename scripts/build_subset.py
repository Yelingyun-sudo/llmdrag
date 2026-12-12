#!/usr/bin/env python
"""Compute and print the stride episode selection (no download).

Writes episode_subset.json into the project root — this artifact is also the
input the ShowUI-pi side will use later so both experiments share exactly the
same 100 episodes.

Usage:
    /opt/paper/showui-pi/.venv/bin/python scripts/build_subset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_drag_eval import data, sampling
from vlm_drag_eval.config import load_eval_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_config", default="config/eval.yaml")
    args = ap.parse_args()

    cfg = load_eval_config(args.eval_config)
    dcfg, scfg = cfg["data"], cfg["sampling"]
    domain_map = data.load_domain_map(Path(dcfg["dex_root"]))
    tasks_by_id = data.load_tasks(Path(dcfg["dex_root"]))

    selection = sampling.select_episodes(
        domain_map,
        domains=scfg["domains"],
        n_per_domain=scfg["n_per_domain"],
        method=scfg.get("method", "stride"),
        stride=scfg["stride"],
        offset=scfg["offset"],
        seed=scfg.get("seed", 0),
    )

    # show task-type coverage per domain so sampling bias is visible up front
    ep2task: dict[int, str] = {}
    import pyarrow.ipc as ipc

    tbl = ipc.open_file(str(Path(dcfg["local_parquet"]).with_suffix(".arrow"))).read_all()
    eps = tbl.column("episode_index").to_pylist()
    tis = tbl.column("task_index").to_pylist()
    for e, t in zip(eps, tis):
        ep2task.setdefault(e, t)

    print(f"Selection (method={scfg.get('method', 'stride')}, "
          f"stride={scfg['stride']}, n_per_domain={scfg['n_per_domain']}):")
    for d, eps_d in selection.items():
        local = [e for e in eps_d if e in ep2task]
        cov = Counter(tasks_by_id.get(ep2task[e], "?") for e in local)
        cov_str = "; ".join(f"{k} x{v}" for k, v in cov.most_common())
        print(f"  {d:<12} {len(eps_d)} eps [{eps_d[0]}..{eps_d[-1]}] "
              f"(local task-type coverage: {cov_str or 'n/a (not in local file)'})")

    project_root = Path(__file__).resolve().parents[1]
    out = {
        "sampling": {k: scfg.get(k) for k in
                     ("domains", "n_per_domain", "stride", "offset", "method", "seed")},
        "selection": selection,
        "episodes": sampling.flatten(selection),
    }
    (project_root / "episode_subset.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    subset_path = project_root / "episode_subset.json"
    print(f"\nWrote {subset_path} ({len(out['episodes'])} episodes)")


if __name__ == "__main__":
    main()
