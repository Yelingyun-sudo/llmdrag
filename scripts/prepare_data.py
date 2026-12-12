#!/usr/bin/env python
"""Prepare the stride-100 DEX subset.

Flow:
  1. Compute selected episodes (stride sampling per domain) from the local
     upstream meta (domain_map.json), write episode_subset.json.
  2. Extract those episodes' rows from the local parquet (covers ep 0-47).
  3. Stream-download each remaining HF parquet file one at a time (~500 MB
     each), extract selected rows, then DELETE the raw download — peak disk
     ~1 GB, final ~1 GB (subset store with all 21 frames per episode).

Usage:
    /opt/paper/showui-pi/.venv/bin/python scripts/prepare_data.py \
        [--eval_config config/eval.yaml] [--dry_run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_drag_eval import data, hfdownload, sampling
from vlm_drag_eval.config import load_eval_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_config", default="config/eval.yaml")
    ap.add_argument("--dry_run", action="store_true",
                    help="only show which episodes/files would be fetched")
    args = ap.parse_args()

    cfg = load_eval_config(args.eval_config)
    dcfg, scfg = cfg["data"], cfg["sampling"]
    dex_root = Path(dcfg["dex_root"])
    subset_root = Path(dcfg["subset_root"])

    domain_map = data.load_domain_map(dex_root)
    tasks_by_id = data.load_tasks(dex_root)

    selection = sampling.select_episodes(
        domain_map,
        domains=scfg["domains"],
        n_per_domain=scfg["n_per_domain"],
        method=scfg.get("method", "stride"),
        stride=scfg["stride"],
        offset=scfg["offset"],
        seed=scfg.get("seed", 0),
    )
    wanted = set(sampling.flatten(selection))
    per_domain_str = {d: f"{len(eps)} eps [{eps[0]}..{eps[-1]}]"
                      for d, eps in selection.items()}
    print(f"Selected {len(wanted)} episodes (stride={scfg['stride']}, "
          f"n_per_domain={scfg['n_per_domain']}):")
    for d, s in per_domain_str.items():
        print(f"  {d:<12} {s}")

    project_root = Path(__file__).resolve().parents[1]
    subset_json = {
        "sampling": {k: scfg.get(k) for k in
                     ("domains", "n_per_domain", "stride", "offset", "method", "seed")},
        "selection": {d: eps for d, eps in selection.items()},
        "episodes": sorted(wanted),
    }
    (project_root / "episode_subset.json").write_text(
        json.dumps(subset_json, indent=1), encoding="utf-8")
    print(f"Wrote {project_root / 'episode_subset.json'}")

    # ------------------------------------------------------------------
    # Extract from local parquet first (episodes 0-47)
    # ------------------------------------------------------------------
    writer = data.SubsetWriter(subset_root)

    local_parquet = Path(dcfg["local_parquet"])
    if local_parquet.is_file():
        n = writer.extract_parquet(local_parquet, wanted, tasks_by_id, domain_map)
        print(f"[local] {local_parquet.name}: +{n} rows "
              f"(episodes found so far: {len(writer.episodes_found)}/{len(wanted)})")
    else:
        print(f"[local] {local_parquet} not found — will download everything")

    remaining = wanted - writer.episodes_found
    if args.dry_run:
        print(f"[dry-run] {len(remaining)} episodes still missing; "
              f"would download remote parquet files until found.")
        return
    if not remaining:
        finalize(writer, subset_root, scfg)
        return

    # ------------------------------------------------------------------
    # Stream through HF parquet files, one download at a time
    # ------------------------------------------------------------------
    files = hfdownload.list_data_files(dcfg["hf_dataset"])
    local_name = Path(dcfg["local_parquet"]).name if dcfg.get("local_parquet") else None
    files = [f for f in files if Path(f).name != local_name]
    print(f"Remote data files in {dcfg['hf_dataset']}: {len(files)} "
          f"(skipping {local_name}, already extracted locally)")
    temp_dir = Path(dcfg["temp_download_dir"])
    try:
        for i, rel in enumerate(files, 1):
            if not remaining:
                break
            print(f"[{i}/{len(files)}] downloading {rel} ...", flush=True)
            local = hfdownload.download_file(dcfg["hf_dataset"], rel, temp_dir)
            n = writer.extract_parquet(local, wanted, tasks_by_id, domain_map)
            remaining = wanted - writer.episodes_found
            print(f"        +{n} rows  (found {len(writer.episodes_found)}/"
                  f"{len(wanted)}, remaining {len(remaining)})", flush=True)
            hfdownload.wipe_temp(temp_dir)
    finally:
        hfdownload.wipe_temp(temp_dir)

    finalize(writer, subset_root, scfg)

    missing = wanted - writer.episodes_found
    if missing:
        print(f"WARNING: {len(missing)} selected episodes never found: "
              f"{sorted(missing)[:10]} ...")
        sys.exit(1)


def finalize(writer: data.SubsetWriter, subset_root: Path, scfg: dict) -> None:
    meta = writer.finalize(subset_root, {
        k: scfg.get(k) for k in
        ("domains", "n_per_domain", "stride", "offset", "method", "seed")
    })
    eps = meta["episodes"]
    print("\n=== Subset store ready ===")
    print(f"  {subset_root}/meta.json           "
          f"({len(eps)} episodes)")
    print(f"  {subset_root}/{data.FIRST_STORE}  ({meta['stores'][data.FIRST_STORE]} rows)")
    print(f"  {subset_root}/{data.ALL_STORE}    ({meta['stores'][data.ALL_STORE]} rows)")
    from collections import Counter
    print("  per-domain:", dict(Counter(v["domain"] for v in eps.values())))


if __name__ == "__main__":
    main()
