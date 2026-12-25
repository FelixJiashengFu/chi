# SPDX-License-Identifier: Apache-2.0
"""Parity, bit-identity, edge-case, and fallback tests for ``chi-rs`` (``_chi_rs``).

Runs on CPU-only environments without requiring CUDA / ``nvalchemi`` by installing
minimal ``nvalchemi`` / ``nvalchemi_models`` stubs when those packages are absent.
"""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"


def _install_minimal_stubs_if_needed() -> None:
    """Allow importing pure-CPU ``chi.data`` submodules without CUDA packages."""
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))

    try:
        import nvalchemi.data  # noqa: F401
        import nvalchemi_models.models.chi.training  # noqa: F401
    except ImportError:
        # Lightweight Batch stub matching the interface read by chi.data.packing.
        class _StubBatch:
            def __init__(self, fields: dict[str, Any], batch_ptr: torch.Tensor) -> None:
                self._fields = dict(fields)
                self.batch_ptr = batch_ptr
                self.num_nodes_per_graph = batch_ptr[1:] - batch_ptr[:-1]
                self.num_graphs = int(self.num_nodes_per_graph.shape[0])
                self.num_nodes = int(batch_ptr[-1].item()) if batch_ptr.numel() else 0
                self.batch_idx = torch.repeat_interleave(
                    torch.arange(self.num_graphs, dtype=torch.long),
                    self.num_nodes_per_graph,
                )

            def __contains__(self, key: str) -> bool:
                return key in self._fields

            def __getitem__(self, key: str) -> Any:
                return self._fields[key]

            def __iter__(self):
                return iter(self._fields.items())

            def __getattr__(self, key: str) -> Any:
                if key in self._fields:
                    return self._fields[key]
                raise AttributeError(key)

        @dataclass
        class _StubChiBatch:
            atomic_numbers: torch.Tensor
            pos: torch.Tensor
            atom_mask: torch.Tensor
            sample_id: torch.Tensor
            fixed: torch.Tensor
            batch: torch.Tensor
            natoms: torch.Tensor
            sample_mask: torch.Tensor
            cell: torch.Tensor
            pbc: torch.Tensor
            charge: torch.Tensor
            spin: torch.Tensor
            dataset_id: torch.Tensor
            targets: dict[str, torch.Tensor]
            num_packs: int
            num_samples: int
            meta: dict[str, Any] = field(default_factory=dict)

        nvalchemi_mod = types.ModuleType("nvalchemi")
        nvalchemi_data_mod = types.ModuleType("nvalchemi.data")
        nvalchemi_data_mod.Batch = _StubBatch
        nvalchemi_mod.data = nvalchemi_data_mod
        sys.modules.setdefault("nvalchemi", nvalchemi_mod)
        sys.modules.setdefault("nvalchemi.data", nvalchemi_data_mod)

        nvm_mod = types.ModuleType("nvalchemi_models")
        nvm_models = types.ModuleType("nvalchemi_models.models")
        nvm_chi = types.ModuleType("nvalchemi_models.models.chi")
        nvm_train = types.ModuleType("nvalchemi_models.models.chi.training")
        nvm_train.ChiBatch = _StubChiBatch
        sys.modules.setdefault("nvalchemi_models", nvm_mod)
        sys.modules.setdefault("nvalchemi_models.models", nvm_models)
        sys.modules.setdefault("nvalchemi_models.models.chi", nvm_chi)
        sys.modules.setdefault("nvalchemi_models.models.chi.training", nvm_train)

        # Prevent chi/data/__init__.py from eagerly importing zarr/adapters when
        # optional training dependencies aren't installed.
        if "chi.data" not in sys.modules:
            import chi  # noqa: F401

            chi_data_pkg = types.ModuleType("chi.data")
            chi_data_pkg.__path__ = [str(_SRC_ROOT / "chi" / "data")]
            chi_data_pkg.__package__ = "chi.data"
            sys.modules["chi.data"] = chi_data_pkg


_install_minimal_stubs_if_needed()

from chi import _rust  # noqa: E402
from chi.data import batch_sampler, index_kernels, packing, reader_common  # noqa: E402
from nvalchemi.data import Batch  # noqa: E402


def _make_stub_batch(
    natoms: list[int],
    *,
    seed: int = 0,
    with_fixed: bool = True,
    with_targets: bool = True,
    nonfinite_sample: int | None = None,
) -> Batch:
    rng = np.random.default_rng(seed)
    n_graphs = len(natoms)
    n_nodes = sum(natoms)
    ptr = torch.tensor([0, *np.cumsum(natoms).tolist()], dtype=torch.long)

    positions = torch.from_numpy(rng.normal(size=(n_nodes, 3)).astype(np.float32))
    if nonfinite_sample is not None and 0 <= nonfinite_sample < n_graphs and natoms[nonfinite_sample] > 0:
        positions[int(ptr[nonfinite_sample].item()), 0] = float("nan")

    fields: dict[str, Any] = {
        "positions": positions,
        "atomic_numbers": torch.from_numpy(rng.integers(1, 80, size=(n_nodes,), dtype=np.int64)),
        "cell": torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n_graphs, 1, 1) * 10.0,
        "pbc": torch.from_numpy(rng.integers(0, 2, size=(n_graphs, 3)).astype(bool)),
        "charge": torch.zeros(n_graphs, dtype=torch.float32),
        "spin": torch.ones(n_graphs, dtype=torch.float32),
        "dataset_id": torch.from_numpy(rng.integers(0, 3, size=(n_graphs,), dtype=np.int64)),
    }
    if with_fixed:
        fields["fixed"] = torch.from_numpy(rng.integers(0, 2, size=(n_nodes,)).astype(bool))
    if with_targets:
        fields["energy"] = torch.from_numpy(rng.normal(scale=10.0, size=(n_graphs, 1)).astype(np.float32))
        fields["forces"] = torch.from_numpy(rng.normal(scale=2.0, size=(n_nodes, 3)).astype(np.float32))
        fields["stress"] = torch.from_numpy(rng.normal(scale=0.5, size=(n_graphs, 6)).astype(np.float32))
    return Batch(fields, ptr)


def _assert_tensor_bitwise_equal(a: torch.Tensor, b: torch.Tensor, name: str) -> None:
    assert a.shape == b.shape, f"{name}: shape mismatch {a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"{name}: dtype mismatch {a.dtype} != {b.dtype}"
    if a.is_floating_point():
        nan_a = torch.isnan(a)
        nan_b = torch.isnan(b)
        assert torch.equal(nan_a, nan_b), f"{name}: NaN mask mismatch"
        assert torch.equal(a[~nan_a], b[~nan_b]), f"{name}: finite values mismatch"
    else:
        assert torch.equal(a, b), f"{name}: exact integer/bool mismatch"


# ---------------------------------------------------------------------------
# 1. Extension availability & runtime CHI_RS=0 toggle
# ---------------------------------------------------------------------------


def test_rust_extension_available_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _rust.available(), "_chi_rs extension must be built and importable in test env"
    monkeypatch.delenv("CHI_RS", raising=False)
    assert _rust.enabled() is True

    for val in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("CHI_RS", val)
        assert _rust.enabled() is False
        assert _rust.niggli_reduce_cell(np.eye(3)) is None
        assert _rust.ffd_binpack([1, 2], 4) is None
        assert _rust.parallel_permutation(10, 0) is None

    monkeypatch.setenv("CHI_RS", "1")
    assert _rust.enabled() is True


# ---------------------------------------------------------------------------
# 2. Niggli reduction parity, invariants & edge cases
# ---------------------------------------------------------------------------


def test_niggli_reduce_cell_parity_and_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2026)
    cells = []

    # 1,500 random sheared triclinic cells (including negative determinant)
    for _ in range(1500):
        base = rng.normal(size=(3, 3))
        base += np.eye(3) * rng.uniform(3.0, 12.0, size=(3,))
        if abs(np.linalg.det(base)) < 1.0:
            base += np.eye(3) * 5.0
        # Apply random unimodular integer shear matrices (det = +-1)
        u = np.eye(3)
        for _ in range(4):
            i, j = rng.choice(3, size=2, replace=False)
            u[i] += rng.integers(-4, 5) * u[j]
        if rng.random() < 0.5:
            u[0] *= -1
        cells.append(u @ base)

    # 200 high-symmetry crystals (cubic, tetragonal, hexagonal, rhombohedral) sheared
    prototypes = [
        np.diag([5.43, 5.43, 5.43]),
        np.diag([4.0, 4.0, 7.2]),
        np.array([[3.2, 0.0, 0.0], [-1.6, 3.2 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 5.2]]),
        np.array([[4.0, 0.5, 0.5], [0.5, 4.0, 0.5], [0.5, 0.5, 4.0]]),
    ]
    for _ in range(200):
        base = prototypes[int(rng.integers(0, len(prototypes)))].copy()
        u = np.eye(3)
        for _ in range(3):
            i, j = rng.choice(3, size=2, replace=False)
            u[i] += rng.integers(-3, 4) * u[j]
        cells.append(u @ base)

    cells_arr = np.stack(cells, axis=0)

    # Compare single-cell Rust vs pure-Python fallback
    rs_results = []
    py_results = []
    monkeypatch.setenv("CHI_RS", "1")
    for c in cells_arr:
        rs_results.append(reader_common.niggli_reduce_cell(c))
    monkeypatch.setenv("CHI_RS", "0")
    for c in cells_arr:
        py_results.append(reader_common.niggli_reduce_cell(c))
    monkeypatch.setenv("CHI_RS", "1")

    batch_rs = _rust.niggli_reduce_cells_batch(cells_arr)
    assert batch_rs is not None
    assert batch_rs.shape == cells_arr.shape

    for idx, (c_in, c_rs, c_py) in enumerate(zip(cells_arr, rs_results, py_results)):
        # Batched Rust matches single-cell Rust bit-for-bit
        assert np.array_equal(batch_rs[idx], c_rs), f"batch mismatch at {idx}"

        # Unimodular lattice preservation + right-handedness
        det_in = abs(float(np.linalg.det(c_in)))
        det_rs = float(np.linalg.det(c_rs))
        assert det_rs > 0.0, f"non-right-handed at {idx}: det={det_rs}"
        assert np.isclose(det_rs, det_in, rtol=1e-9, atol=1e-9)
        u_mat = c_rs @ np.linalg.inv(c_in)
        assert np.allclose(u_mat, np.round(u_mat), atol=1e-7), f"non-integer transform at {idx}"
        assert abs(abs(np.linalg.det(np.round(u_mat))) - 1.0) < 1e-6

        # Metric parity with pure Python implementation
        def _metric(m: np.ndarray) -> np.ndarray:
            a, b, c = m[0], m[1], m[2]
            return np.array([a @ a, b @ b, c @ c, 2 * (b @ c), 2 * (a @ c), 2 * (a @ b)])

        m_rs = _metric(c_rs)
        m_py = _metric(c_py)
        assert np.allclose(m_rs, m_py, rtol=1e-8, atol=1e-8), (
            f"metric mismatch at {idx}: rs={m_rs} vs py={m_py}"
        )


def test_niggli_edge_cases_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHI_RS", "1")
    # Non-finite input triggers automatic fallback to Python (no panic/crash)
    bad = np.eye(3)
    bad[0, 0] = np.nan
    assert _rust.niggli_reduce_cell(bad) is None
    out_bad = reader_common.niggli_reduce_cell(bad)
    assert out_bad.shape == (3, 3)

    # Zero-volume degenerate cell returns input copy cleanly
    singular = np.zeros((3, 3), dtype=np.float64)
    rs_sing = reader_common.niggli_reduce_cell(singular)
    monkeypatch.setenv("CHI_RS", "0")
    py_sing = reader_common.niggli_reduce_cell(singular)
    assert np.array_equal(rs_sing, py_sing)

    # Wrong shape returns None on the raw Rust wrapper
    monkeypatch.setenv("CHI_RS", "1")
    assert _rust.niggli_reduce_cell(np.zeros((2, 3))) is None


# ---------------------------------------------------------------------------
# 3. FFD bin-packing & pack_batch bit-for-bit parity
# ---------------------------------------------------------------------------


def test_ffd_binpack_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    for trial in range(100):
        n = int(rng.integers(0, 400))
        max_bin = int(rng.integers(10, 351))
        sizes = rng.integers(1, max_bin + 1, size=n).tolist()
        monkeypatch.setenv("CHI_RS", "1")
        rs_bins = _rust.ffd_binpack(sizes, max_bin)
        monkeypatch.setenv("CHI_RS", "0")
        py_bins = packing._first_fit_decreasing_binpack(sizes, max_bin)
        assert rs_bins == py_bins, f"FFD mismatch on trial {trial}"


@pytest.mark.parametrize(
    ("fixed_num_packs", "with_fixed", "with_routing", "nonfinite_sample", "fmax"),
    [
        (None, True, False, None, None),
        (20, True, False, None, None),  # padded fixed_num_packs
        (5, True, False, None, None),  # overflowing fixed_num_packs
        (None, False, True, 3, {0: 1.5, 1: 2.0}),  # routed targets + nonfinite + fmax drop
        (4, True, True, 0, {0: 0.0, 1: 0.0, 2: 0.0}),  # all samples dropped -> empty packs
    ],
)
def test_pack_batch_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    fixed_num_packs: int | None,
    with_fixed: bool,
    with_routing: bool,
    nonfinite_sample: int | None,
    fmax: dict[int, float] | None,
) -> None:
    rng = np.random.default_rng(123)
    natoms = rng.integers(1, 140, size=60).tolist()
    batch = _make_stub_batch(
        natoms,
        seed=42,
        with_fixed=with_fixed,
        with_targets=True,
        nonfinite_sample=nonfinite_sample,
    )
    routing = (
        {
            "energy": {0: "e_lot0", 1: "e_lot1", 2: "e_lot0"},
            "forces": {0: "f_lot0", 1: "f_lot1", 2: "f_lot0"},
            "stress": {0: "s_lot0", 1: "s_lot1", 2: "s_lot0"},
        }
        if with_routing
        else None
    )

    kwargs = dict(
        max_atoms_per_pack=350,
        fixed_num_packs=fixed_num_packs,
        max_num_samples=64,
        pad_value=-9.0,
        target_routing=routing,
        fmax_filter=fmax,
    )

    monkeypatch.setenv("CHI_RS", "1")
    out_rs = packing.pack_batch(batch, **kwargs)
    monkeypatch.setenv("CHI_RS", "0")
    out_py = packing.pack_batch(batch, **kwargs)

    assert out_rs.num_packs == out_py.num_packs
    assert out_rs.num_samples == out_py.num_samples
    for attr in (
        "atomic_numbers",
        "pos",
        "atom_mask",
        "sample_id",
        "fixed",
        "batch",
        "natoms",
        "sample_mask",
        "cell",
        "pbc",
        "charge",
        "spin",
        "dataset_id",
    ):
        _assert_tensor_bitwise_equal(getattr(out_rs, attr), getattr(out_py, attr), attr)

    assert set(out_rs.targets.keys()) == set(out_py.targets.keys())
    for k in out_rs.targets:
        _assert_tensor_bitwise_equal(out_rs.targets[k], out_py.targets[k], f"targets[{k}]")

    for k in (
        "num_nodes",
        "max_atoms_per_pack",
        "num_samples_dropped",
        "num_samples_dropped_fmax",
        "num_samples_dropped_nonfinite",
        "natoms_list",
        "dataset_id_list",
    ):
        assert out_rs.meta[k] == out_py.meta[k], f"meta[{k}] mismatch"
    _assert_tensor_bitwise_equal(
        out_rs.meta["packed_to_flat_index"],
        out_py.meta["packed_to_flat_index"],
        "packed_to_flat_index",
    )
    _assert_tensor_bitwise_equal(
        out_rs.meta["flat_to_packed_index"],
        out_py.meta["flat_to_packed_index"],
        "flat_to_packed_index",
    )


# ---------------------------------------------------------------------------
# 4. SplitMix64 bucket shuffle, greedy_offsets & _prepare_batches bit-identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 17, 1024, 150_000])
@pytest.mark.parametrize("seed", [0, 42, 2**32 + 999])
def test_parallel_permutation_bit_exact(monkeypatch: pytest.MonkeyPatch, n: int, seed: int) -> None:
    monkeypatch.setenv("CHI_RS", "1")
    rs = index_kernels._parallel_permutation(n, seed)
    monkeypatch.setenv("CHI_RS", "0")
    nb = index_kernels._parallel_permutation(n, seed)
    assert rs.dtype == nb.dtype == np.int64
    assert np.array_equal(rs, nb)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.int16])
def test_shuffle_index_and_payload_bit_exact(monkeypatch: pytest.MonkeyPatch, dtype: Any) -> None:
    rng = np.random.default_rng(99)
    payload = rng.integers(1, 350, size=120_000, dtype=dtype)
    monkeypatch.setenv("CHI_RS", "1")
    ord_rs, pay_rs = index_kernels._shuffle_index_and_payload(payload, 777)
    monkeypatch.setenv("CHI_RS", "0")
    ord_nb, pay_nb = index_kernels._shuffle_index_and_payload(payload, 777)
    assert ord_rs.dtype == ord_nb.dtype == np.int64
    assert pay_rs.dtype == pay_nb.dtype == dtype
    assert np.array_equal(ord_rs, ord_nb)
    assert np.array_equal(pay_rs, pay_nb)
    # Note: int16 is intentionally unsupported in Rust -> must fall back cleanly to Numba
    if dtype == np.int16:
        monkeypatch.setenv("CHI_RS", "1")
        assert _rust.shuffle_index_and_payload(payload, 777) is None


@pytest.mark.parametrize("ord_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("min_atoms", [0, 5000, 19_900, 99_999])
@pytest.mark.parametrize("cap", [4, 256, 10_000])
def test_greedy_offsets_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    ord_dtype: Any,
    min_atoms: int,
    cap: int,
) -> None:
    rng = np.random.default_rng(314)
    m = 50_000
    kept_order = rng.permutation(m).astype(ord_dtype)
    kept_natoms = rng.integers(1, 350, size=m, dtype=np.int64)

    monkeypatch.setenv("CHI_RS", "1")
    flat_rs, off_rs, cap_rs = index_kernels._greedy_offsets(
        kept_order, kept_natoms, budget=20_000, cap=cap, min_atoms=min_atoms
    )
    monkeypatch.setenv("CHI_RS", "0")
    flat_nb, off_nb, cap_nb = index_kernels._greedy_offsets(
        kept_order, kept_natoms, budget=20_000, cap=cap, min_atoms=min_atoms
    )

    assert flat_rs.dtype == flat_nb.dtype == ord_dtype
    assert off_rs.dtype == off_nb.dtype == np.int64
    assert cap_rs == cap_nb
    assert np.array_equal(flat_rs, flat_nb)
    assert np.array_equal(off_rs, off_nb)
    if min_atoms == 0:
        assert flat_rs is kept_order, "zero-copy reuse violated when no batches dropped"


def test_greedy_offsets_empty_input(monkeypatch: pytest.MonkeyPatch) -> None:
    empty_ord = np.empty(0, dtype=np.int32)
    empty_nat = np.empty(0, dtype=np.int64)
    monkeypatch.setenv("CHI_RS", "1")
    flat_rs, off_rs, cap_rs = index_kernels._greedy_offsets(empty_ord, empty_nat, budget=100, cap=10, min_atoms=0)
    monkeypatch.setenv("CHI_RS", "0")
    flat_nb, off_nb, cap_nb = index_kernels._greedy_offsets(empty_ord, empty_nat, budget=100, cap=10, min_atoms=0)
    assert np.array_equal(flat_rs, flat_nb)
    assert np.array_equal(off_rs, off_nb)
    assert cap_rs == cap_nb == 0


def test_prepare_batches_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2027)
    natoms_data = rng.integers(0, 420, size=25_000, dtype=np.int64)

    class _FakeDataset:
        def __len__(self) -> int:
            return int(natoms_data.shape[0])

        def get_metadata(self, key: str, indices: Any) -> np.ndarray:
            assert key == "natoms"
            return natoms_data[np.asarray(indices, dtype=np.int64)]

    ds = _FakeDataset()
    for shuffle in (False, True):
        for min_atoms in (0, 15_000):
            sampler_rs = batch_sampler.ToolkitBatchSampler(
                ds,
                max_atoms_per_rank=20_000,
                max_atoms_per_pack=350,
                min_atoms=min_atoms,
                max_num_samples_per_batch=300,
                shuffle=shuffle,
                seed=17,
            )
            sampler_py = batch_sampler.ToolkitBatchSampler(
                ds,
                max_atoms_per_rank=20_000,
                max_atoms_per_pack=350,
                min_atoms=min_atoms,
                max_num_samples_per_batch=300,
                shuffle=shuffle,
                seed=17,
            )
            monkeypatch.setenv("CHI_RS", "1")
            b_rs = sampler_rs._prepare_batches()
            monkeypatch.setenv("CHI_RS", "0")
            b_py = sampler_py._prepare_batches()
            assert b_rs == b_py
            assert sampler_rs.samples_filtered == sampler_py.samples_filtered
            assert sampler_rs.samples_capped == sampler_py.samples_capped
