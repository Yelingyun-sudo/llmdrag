"""HuggingFace helpers: list the benchmark's parquet files, download one at a
time into a scratch cache that the caller wipes after extraction.
"""

from __future__ import annotations

from pathlib import Path


def list_data_files(dataset_id: str) -> list[str]:
    """Sorted repo-relative paths of test/parquet/data/**/*.parquet."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id=dataset_id, repo_type="dataset")
    return sorted(
        p for p in files
        if p.startswith("test/parquet/data/") and p.endswith(".parquet")
    )


def download_file(dataset_id: str, rel_path: str, temp_dir: str | Path) -> Path:
    """Download one file into an isolated cache dir; caller deletes temp_dir after use."""
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(
        repo_id=dataset_id, filename=rel_path, repo_type="dataset",
        cache_dir=str(temp_dir),
    )
    return Path(local)


def wipe_temp(temp_dir: str | Path) -> None:
    """Delete everything under the scratch download cache to reclaim disk."""
    import shutil

    temp = Path(temp_dir)
    if temp.is_dir():
        shutil.rmtree(temp, ignore_errors=True)
