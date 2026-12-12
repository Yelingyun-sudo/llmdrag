"""DEX subset store: extract the selected episodes' rows from (local or freshly
downloaded) parquet files into two compact Arrow IPC streams plus a meta.json.

Store layout under ``subset_root``:
    meta.json           {config, episodes: {ep: {domain, task, n_frames, gt_start,
                                  gt_end, gt_actions}}}   (gt_actions = all 21 [btn,x,y])
    frames_first.arrow  only frame 0 of every episode (what one-shot eval needs, ~50 MB)
    frames_all.arrow    every frame (for the ShowUI-pi same-subset run / future Phase 2)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("episode_index", pa.int64()),
    ("frame_index", pa.int64()),
    ("task_index", pa.int64()),
    ("action", pa.list_(pa.float64())),
    ("image_bytes", pa.binary()),
])

META_NAME = "meta.json"
FIRST_STORE = "frames_first.arrow"
ALL_STORE = "frames_all.arrow"


class SubsetWriter:
    """Incrementally append selected rows from many source files into two IPC streams."""

    def __init__(self, subset_root: Path):
        subset_root.mkdir(parents=True, exist_ok=True)
        self._sink_all = pa.OSFile(str(subset_root / ALL_STORE), "wb")
        self._sink_first = pa.OSFile(str(subset_root / FIRST_STORE), "wb")
        self._w_all = ipc.new_stream(self._sink_all, SCHEMA)
        self._w_first = ipc.new_stream(self._sink_first, SCHEMA)
        self.n_rows_all = 0
        self.n_rows_first = 0
        self._episodes_seen: dict[int, dict] = {}

    @property
    def episodes_found(self) -> set[int]:
        return set(self._episodes_seen)

    def extract_parquet(self, parquet_path: Path, wanted_eps: set[int],
                        tasks_by_id: dict[int, str], domain_map: dict[int, str],
                        batch_size: int = 32) -> int:
        """Stream one parquet file; keep rows of wanted episodes. Returns rows added."""
        pf = pq.ParquetFile(str(parquet_path))
        buf_all: list[dict] = []
        buf_first: list[dict] = []

        for batch in pf.iter_batches(batch_size=batch_size, columns=[
            "episode_index", "frame_index", "task_index", "action",
            "observation.images.screen",
        ]):
            d = batch.to_pylist()
            for row in d:
                ep = int(row["episode_index"])
                if ep not in wanted_eps or ep in self._episodes_seen:
                    continue
                cell = row["observation.images.screen"]
                raw = cell["bytes"] if isinstance(cell, dict) else cell
                action = [float(v) for v in row["action"]]
                rec = {
                    "episode_index": ep,
                    "frame_index": int(row["frame_index"]),
                    "task_index": int(row["task_index"]),
                    "action": action,
                    "image_bytes": raw,
                }
                buf_all.append(rec)
                if rec["frame_index"] == 0:
                    buf_first.append(rec)

        if not buf_all:
            return 0

        # sort by (episode, frame) so meta gt_* and store order are deterministic
        buf_all.sort(key=lambda r: (r["episode_index"], r["frame_index"]))
        buf_first.sort(key=lambda r: r["episode_index"])

        self._write(buf_all, self._w_all)
        self.n_rows_all += len(buf_all)
        self._write(buf_first, self._w_first)
        self.n_rows_first += len(buf_first)

        # buf_all is already sorted by (episode, frame), so per-episode actions are ordered
        for ep in {r["episode_index"] for r in buf_all}:
            acts = [r["action"] for r in buf_all if r["episode_index"] == ep]
            task_idx = next(r["task_index"] for r in buf_all if r["episode_index"] == ep)
            self._episodes_seen[ep] = {
                "domain": domain_map.get(ep, "?"),
                "task": tasks_by_id.get(task_idx, ""),
                "n_frames": len(acts),
                "gt_start": [acts[0][1], acts[0][2]],
                "gt_end": [acts[-1][1], acts[-1][2]],
                "gt_actions": acts,
            }
        return len(buf_all)

    def _write(self, records: list[dict], writer) -> None:
        cols = {
            "episode_index": pa.array([r["episode_index"] for r in records], pa.int64()),
            "frame_index": pa.array([r["frame_index"] for r in records], pa.int64()),
            "task_index": pa.array([r["task_index"] for r in records], pa.int64()),
            "action": pa.array([r["action"] for r in records], pa.list_(pa.float64())),
            "image_bytes": pa.array([r["image_bytes"] for r in records], pa.binary()),
        }
        writer.write_batch(pa.record_batch(cols, schema=SCHEMA))

    def finalize(self, subset_root: Path, sampling_cfg: dict) -> dict:
        self._w_all.close()
        self._w_first.close()
        self._sink_all.close()
        self._sink_first.close()
        meta = {
            "sampling": sampling_cfg,
            "episodes": {str(k): v for k, v in sorted(self._episodes_seen.items())},
            "stores": {FIRST_STORE: self.n_rows_first, ALL_STORE: self.n_rows_all},
        }
        (subset_root / META_NAME).write_text(
            json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        return meta


def load_meta(subset_root: Path) -> dict:
    return json.loads((subset_root / META_NAME).read_text(encoding="utf-8"))


def load_first_frames(subset_root: Path) -> dict[int, dict]:
    """{episode_index: {frame_index, task_index, action, image_bytes}} for frame 0."""
    path = subset_root / FIRST_STORE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found — run scripts/prepare_data.py first"
        )
    tbl = ipc.open_stream(str(path)).read_all()
    out: dict[int, dict] = {}
    eps = tbl.column("episode_index").to_pylist()
    for i, ep in enumerate(eps):
        out[int(ep)] = {
            "frame_index": tbl.column("frame_index")[i].as_py(),
            "task_index": tbl.column("task_index")[i].as_py(),
            "action": tbl.column("action")[i].as_py(),
            "image_bytes": tbl.column("image_bytes")[i].as_py(),
        }
    return out


def decode_png_size(png_bytes: bytes) -> tuple[int, int]:
    """(width, height) without full decode."""
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        return im.size


def load_domain_map(dex_root: Path) -> dict[int, str]:
    dm = json.loads((dex_root / "meta" / "domain_map.json").read_text())
    return {int(k): str(v) for k, v in dm.items()}


def load_tasks(dex_root: Path) -> dict[int, str]:
    import pandas as pd

    tasks = pd.read_parquet(dex_root / "meta" / "tasks.parquet")
    return {
        int(tasks.iloc[i]["task_index"]): str(tasks.index[i])
        for i in range(len(tasks))
    }
