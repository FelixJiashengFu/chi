# SPDX-License-Identifier: Apache-2.0
"""Optional Rust acceleration kernels (``_chi_rs``) with automatic Python fallback.

Set ``CHI_RS=0`` (or ``false`` / ``off``) in the environment to force the pure
Python / Numba paths at runtime for A/B benchmarking or debugging.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np


__all__ = [
    "available",
    "build_pack_layout",
    "enabled",
    "ffd_binpack",
    "greedy_offsets",
    "niggli_reduce_cell",
    "niggli_reduce_cells_batch",
    "parallel_permutation",
    "prepare_batches_greedy",
    "shuffle_index_and_payload",
]

try:
    import _chi_rs as _EXT
except Exception:  # noqa: BLE001 - optional compiled extension
    _EXT = None


def _env_disabled() -> bool:
    raw = os.environ.get("CHI_RS", "").strip().lower()
    return raw in {"0", "false", "no", "off"}


def available() -> bool:
    """True when the compiled ``_chi_rs`` extension is importable."""
    return _EXT is not None


def enabled() -> bool:
    """True when ``_chi_rs`` is installed and not disabled via ``CHI_RS=0``."""
    return _EXT is not None and not _env_disabled()


def niggli_reduce_cell(cell: np.ndarray, eps_factor: float = 1e-5, max_iter: int = 10000) -> np.ndarray | None:
    """Rust Krivy-Gruber Niggli reduction, or ``None`` when unavailable/unsupported."""
    if not enabled():
        return None
    try:
        arr = np.ascontiguousarray(cell, dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(arr)):
            return None
        return _EXT.niggli_reduce_cell(arr, float(eps_factor), int(max_iter))
    except Exception:  # noqa: BLE001 - fall back to Python on any edge case
        return None


def niggli_reduce_cells_batch(
    cells: np.ndarray, eps_factor: float = 1e-5, max_iter: int = 10000
) -> np.ndarray | None:
    """Batched parallel Rust Niggli reduction for ``(N, 3, 3)`` cells."""
    if not enabled():
        return None
    try:
        arr = np.ascontiguousarray(cells, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (3, 3) or not np.all(np.isfinite(arr)):
            return None
        return _EXT.niggli_reduce_cells_batch(arr, float(eps_factor), int(max_iter))
    except Exception:  # noqa: BLE001
        return None


def ffd_binpack(sizes: Sequence[int], max_bin_size: int) -> list[list[int]] | None:
    """Exact First-Fit Decreasing bin-packing, or ``None`` when unavailable."""
    if not enabled():
        return None
    try:
        return _EXT.ffd_binpack([int(s) for s in sizes], int(max_bin_size))
    except Exception:  # noqa: BLE001
        return None


def build_pack_layout(
    natoms: np.ndarray,
    batch_ptr: np.ndarray,
    kept_samples: np.ndarray,
    max_atoms_per_pack: int,
    fixed_num_packs: int | None,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int], int] | None:
    """Fused FFD + dense pack index layout construction, or ``None`` when unavailable."""
    if not enabled():
        return None
    try:
        nat = np.ascontiguousarray(natoms, dtype=np.int64)
        ptr = np.ascontiguousarray(batch_ptr, dtype=np.int64)
        kept = np.ascontiguousarray(kept_samples, dtype=np.int64)
        return _EXT.build_pack_layout(
            nat,
            ptr,
            kept,
            int(max_atoms_per_pack),
            None if fixed_num_packs is None else int(fixed_num_packs),
            int(num_nodes),
        )
    except Exception:  # noqa: BLE001
        return None


def parallel_permutation(n: int, seed: int) -> np.ndarray | None:
    """Bit-exact SplitMix64 8192-bucket parallel permutation, or ``None``."""
    if not enabled():
        return None
    try:
        return _EXT.parallel_permutation(int(n), int(seed) & 0xFFFF_FFFF_FFFF_FFFF)
    except Exception:  # noqa: BLE001
        return None


def shuffle_index_and_payload(payload: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Bit-exact payload-fused bucket shuffle for ``int32`` or ``int64`` payloads."""
    if not enabled():
        return None
    try:
        s = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
        if payload.dtype == np.int32:
            arr = np.ascontiguousarray(payload, dtype=np.int32)
            return _EXT.shuffle_index_and_payload_i32(arr, s)
        if payload.dtype == np.int64:
            arr = np.ascontiguousarray(payload, dtype=np.int64)
            return _EXT.shuffle_index_and_payload_i64(arr, s)
        return None
    except Exception:  # noqa: BLE001
        return None


def greedy_offsets(
    kept_order: np.ndarray,
    kept_natoms: np.ndarray,
    *,
    budget: int,
    cap: int,
    min_atoms: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Bit-exact two-pass greedy atom-budget packing & compaction, or ``None``."""
    if not enabled():
        return None
    try:
        nat = np.ascontiguousarray(kept_natoms, dtype=np.int64)
        b, c, ma = int(budget), int(cap), int(min_atoms)
        if kept_order.dtype == np.int32:
            ord_arr = np.ascontiguousarray(kept_order, dtype=np.int32)
            flat_opt, offsets, capped = _EXT.greedy_offsets_i32(ord_arr, nat, b, c, ma)
            return (kept_order if flat_opt is None else flat_opt), offsets, int(capped)
        if kept_order.dtype == np.int64:
            ord_arr = np.ascontiguousarray(kept_order, dtype=np.int64)
            flat_opt, offsets, capped = _EXT.greedy_offsets_i64(ord_arr, nat, b, c, ma)
            return (kept_order if flat_opt is None else flat_opt), offsets, int(capped)
        return None
    except Exception:  # noqa: BLE001
        return None


def prepare_batches_greedy(
    order: Sequence[int] | np.ndarray,
    natoms: Sequence[int] | np.ndarray,
    *,
    max_atoms_per_rank: int,
    max_atoms_per_pack: int,
    min_atoms: int,
    max_num_samples_per_batch: int,
) -> tuple[list[list[int]], int, int] | None:
    """Bit-exact inline greedy batch packing for ``ToolkitBatchSampler._prepare_batches``."""
    if not enabled():
        return None
    try:
        ord_arr = np.ascontiguousarray(order, dtype=np.int64)
        nat_arr = np.ascontiguousarray(natoms, dtype=np.int64)
        batches, filtered, capped = _EXT.prepare_batches_greedy(
            ord_arr,
            nat_arr,
            int(max_atoms_per_rank),
            int(max_atoms_per_pack),
            int(min_atoms),
            int(max_num_samples_per_batch),
        )
        return batches, int(filtered), int(capped)
    except Exception:  # noqa: BLE001
        return None
