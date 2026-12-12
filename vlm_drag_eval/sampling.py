"""Deterministic per-domain episode selection (first / stride / random).

Each DEX domain holds 101 episodes. With ``n_per_domain=20, stride=5, offset=0``
we take positions 0,5,10,...,95 of the domain-sorted episode list, which spreads
the sample across the whole domain — covering both captcha collection batches
and all captcha sub-types (drag-and-drop / rotate / slide) roughly in proportion.
"""

from __future__ import annotations

import random

DOMAINS = ["captcha", "premiere", "desktop", "powerpoint", "handwriting"]


def select_episodes(
    domain_map: dict[int, str],
    domains: list[str] | None = None,
    n_per_domain: int = 20,
    method: str = "stride",
    stride: int = 5,
    offset: int = 0,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Return {domain: [episode_index, ...]} of at most ``n_per_domain`` each."""
    domains = domains or DOMAINS
    out: dict[str, list[int]] = {}
    for d in domains:
        eps = sorted(e for e, dd in domain_map.items() if dd == d)
        if not eps:
            raise ValueError(f"domain '{d}' has no episodes in domain_map")
        if method == "first":
            picked = eps[:n_per_domain]
        elif method == "stride":
            picked = eps[offset : offset + stride * n_per_domain : stride][:n_per_domain]
        elif method == "random":
            rng = random.Random(seed)
            picked = sorted(rng.sample(eps, min(n_per_domain, len(eps))))
        else:
            raise ValueError(f"unknown sampling method: {method}")
        out[d] = picked
    return out


def flatten(selection: dict[str, list[int]]) -> list[int]:
    return sorted(e for eps in selection.values() for e in eps)
