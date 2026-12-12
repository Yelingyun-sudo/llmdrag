"""Config loading (YAML with JSON fallback).

Both configs are plain dicts; every consumer uses ``.get`` with its own
defaults so a missing key never crashes a run.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_EVAL_CONFIG = {
    "data": {
        "dex_root": "/opt/paper/data/dex",            # upstream meta (domain_map / tasks)
        "subset_root": "/opt/paper/data/dex_stride100",  # our extracted 100-episode store
        "hf_dataset": "h-siyuan/ScreenDrag",
        "temp_download_dir": "/opt/paper/data/.downloads",
        "local_parquet": "/opt/paper/data/dex/data/chunk-000/file-000.parquet",
    },
    "sampling": {
        "domains": ["captcha", "premiere", "desktop", "powerpoint", "handwriting"],
        "n_per_domain": 20,
        "stride": 5,
        "offset": 0,
    },
    "eval": {
        "threshold_px": 20.0,
        "action_w": 1920.0,
        "action_h": 1080.0,
        "prompt": "basic",
        "max_corrective_retries": 1,
        "request_interval_s": 0.5,
        "max_image_edge": None,   # None = send the screenshot as-is
        "seed": 0,
    },
}


def _read_dict(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "PyYAML is not installed in this venv. Either `pip install pyyaml` "
                "or convert the config to .json (same structure)."
            ) from e
        return yaml.safe_load(text)
    return json.loads(text)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_eval_config(path: str | Path = "config/eval.yaml") -> dict:
    """Load eval.yaml on top of DEFAULT_EVAL_CONFIG."""
    p = Path(path)
    if not p.is_file():
        return json.loads(json.dumps(DEFAULT_EVAL_CONFIG))  # deep copy
    return _deep_merge(DEFAULT_EVAL_CONFIG, _read_dict(p))


def load_models_config(path: str | Path = "config/models.yaml") -> dict:
    return _read_dict(path).get("models", {})


def resolve_api_key(entry: dict) -> str | None:
    """Inline ``api_key`` wins if non-placeholder; otherwise ``api_key_env`` env var."""
    inline = entry.get("api_key")
    if inline and not str(inline).startswith("sk-xxx"):
        return str(inline)
    env_name = entry.get("api_key_env")
    if env_name:
        import os
        val = os.environ.get(env_name)
        if val:
            return val
    return (inline or None) if inline else None
