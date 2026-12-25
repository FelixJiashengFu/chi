// SPDX-License-Identifier: Apache-2.0
//
// PyO3 entry points for `_chi_rs`, accelerating verified CPU hotspots in the
// Chi (χ₀) data pipeline:
//   1. Krivy-Gruber Niggli cell reduction (`niggli_reduce_cell`, `niggli_reduce_cells_batch`)
//   2. First-Fit Decreasing bin-packing and dense pack layout construction
//      (`ffd_binpack`, `build_pack_layout`)
//   3. Bit-exact SplitMix64 parallel bucket shuffle & greedy atom-budget epoch
//      index kernels (`parallel_permutation`, `shuffle_index_and_payload_i32`,
//      `shuffle_index_and_payload_i64`, `greedy_offsets_i32`, `greedy_offsets_i64`,
//      `prepare_batches_greedy`).

mod index_kernels;
mod niggli;
mod packing;

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[pyfunction]
#[pyo3(signature = (cell, eps_factor=1e-5, max_iter=10000))]
fn niggli_reduce_cell<'py>(
    py: Python<'py>,
    cell: PyReadonlyArray2<'py, f64>,
    eps_factor: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let view = cell.as_array();
    if view.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "cell must have shape (3, 3); got {:?}",
            view.shape()
        )));
    }
    let arr = [
        [view[[0, 0]], view[[0, 1]], view[[0, 2]]],
        [view[[1, 0]], view[[1, 1]], view[[1, 2]]],
        [view[[2, 0]], view[[2, 1]], view[[2, 2]]],
    ];
    let reduced = niggli::niggli_reduce_cell_3x3(arr, eps_factor, max_iter);
    let flat = vec![
        reduced[0][0], reduced[0][1], reduced[0][2],
        reduced[1][0], reduced[1][1], reduced[1][2],
        reduced[2][0], reduced[2][1], reduced[2][2],
    ];
    Ok(PyArray1::from_vec(py, flat).reshape([3, 3])?)
}

#[pyfunction]
#[pyo3(signature = (cells, eps_factor=1e-5, max_iter=10000))]
fn niggli_reduce_cells_batch<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray3<'py, f64>,
    eps_factor: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let view = cells.as_array();
    let shape = view.shape();
    if shape[1] != 3 || shape[2] != 3 {
        return Err(PyValueError::new_err(format!(
            "cells must have shape (N, 3, 3); got {:?}",
            shape
        )));
    }
    let n = shape[0];
    let inputs: Vec<[[f64; 3]; 3]> = (0..n)
        .map(|i| {
            [
                [view[[i, 0, 0]], view[[i, 0, 1]], view[[i, 0, 2]]],
                [view[[i, 1, 0]], view[[i, 1, 1]], view[[i, 1, 2]]],
                [view[[i, 2, 0]], view[[i, 2, 1]], view[[i, 2, 2]]],
            ]
        })
        .collect();
    let reduced: Vec<[[f64; 3]; 3]> = py.allow_threads(|| {
        inputs
            .par_iter()
            .map(|&c| niggli::niggli_reduce_cell_3x3(c, eps_factor, max_iter))
            .collect()
    });
    let mut flat = Vec::with_capacity(n * 9);
    for r in reduced {
        flat.extend_from_slice(&r[0]);
        flat.extend_from_slice(&r[1]);
        flat.extend_from_slice(&r[2]);
    }
    Ok(PyArray1::from_vec(py, flat).reshape([n, 3, 3])?)
}

#[pyfunction]
fn ffd_binpack(sizes: Vec<i64>, max_bin_size: i64) -> Vec<Vec<usize>> {
    packing::ffd_binpack(&sizes, max_bin_size)
}

#[pyfunction]
#[pyo3(signature = (natoms, batch_ptr, kept_samples, max_atoms_per_pack, fixed_num_packs, num_nodes))]
fn build_pack_layout<'py>(
    py: Python<'py>,
    natoms: PyReadonlyArray1<'py, i64>,
    batch_ptr: PyReadonlyArray1<'py, i64>,
    kept_samples: PyReadonlyArray1<'py, i64>,
    max_atoms_per_pack: usize,
    fixed_num_packs: Option<usize>,
    num_nodes: usize,
) -> PyResult<(
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    Vec<i64>,
    usize,
)> {
    let nat = natoms.as_slice()?;
    let ptr = batch_ptr.as_slice()?;
    let kept = kept_samples.as_slice()?;
    let layout = py.allow_threads(|| {
        packing::build_pack_layout(nat, ptr, kept, max_atoms_per_pack, fixed_num_packs, num_nodes)
    });
    let p = layout.num_packs;
    let m = max_atoms_per_pack;
    let sample_id = PyArray1::from_vec(py, layout.sample_id).reshape([p, m])?;
    let atom_mask = PyArray1::from_vec(py, layout.atom_mask).reshape([p, m])?;
    let packed_to_flat = PyArray1::from_vec(py, layout.packed_to_flat).reshape([p, m])?;
    let flat_to_packed = PyArray1::from_vec(py, layout.flat_to_packed);
    Ok((
        sample_id,
        atom_mask,
        packed_to_flat,
        flat_to_packed,
        layout.overflow_dropped,
        layout.raw_num_packs,
    ))
}

#[pyfunction]
fn parallel_permutation<'py>(py: Python<'py>, n: usize, seed: u64) -> Bound<'py, PyArray1<i64>> {
    let out = py.allow_threads(|| index_kernels::parallel_permutation(n, seed));
    PyArray1::from_vec(py, out)
}

#[pyfunction]
fn shuffle_index_and_payload_i32<'py>(
    py: Python<'py>,
    payload: PyReadonlyArray1<'py, i32>,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>)> {
    let slice = payload.as_slice()?;
    let (order, pay) = py.allow_threads(|| index_kernels::shuffle_index_and_payload(slice, seed));
    Ok((PyArray1::from_vec(py, order), PyArray1::from_vec(py, pay)))
}

#[pyfunction]
fn shuffle_index_and_payload_i64<'py>(
    py: Python<'py>,
    payload: PyReadonlyArray1<'py, i64>,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let slice = payload.as_slice()?;
    let (order, pay) = py.allow_threads(|| index_kernels::shuffle_index_and_payload(slice, seed));
    Ok((PyArray1::from_vec(py, order), PyArray1::from_vec(py, pay)))
}

#[pyfunction]
fn greedy_offsets_i32<'py>(
    py: Python<'py>,
    kept_order: PyReadonlyArray1<'py, i32>,
    kept_natoms: PyReadonlyArray1<'py, i64>,
    budget: i64,
    cap: i64,
    min_atoms: i64,
) -> PyResult<(Option<Bound<'py, PyArray1<i32>>>, Bound<'py, PyArray1<i64>>, i64)> {
    let ord = kept_order.as_slice()?;
    let nat = kept_natoms.as_slice()?;
    let (flat_opt, offsets, capped) =
        py.allow_threads(|| index_kernels::greedy_offsets(ord, nat, budget, cap, min_atoms));
    let flat_py = flat_opt.map(|v| PyArray1::from_vec(py, v));
    Ok((flat_py, PyArray1::from_vec(py, offsets), capped))
}

#[pyfunction]
fn greedy_offsets_i64<'py>(
    py: Python<'py>,
    kept_order: PyReadonlyArray1<'py, i64>,
    kept_natoms: PyReadonlyArray1<'py, i64>,
    budget: i64,
    cap: i64,
    min_atoms: i64,
) -> PyResult<(Option<Bound<'py, PyArray1<i64>>>, Bound<'py, PyArray1<i64>>, i64)> {
    let ord = kept_order.as_slice()?;
    let nat = kept_natoms.as_slice()?;
    let (flat_opt, offsets, capped) =
        py.allow_threads(|| index_kernels::greedy_offsets(ord, nat, budget, cap, min_atoms));
    let flat_py = flat_opt.map(|v| PyArray1::from_vec(py, v));
    Ok((flat_py, PyArray1::from_vec(py, offsets), capped))
}

#[pyfunction]
fn prepare_batches_greedy<'py>(
    py: Python<'py>,
    order: PyReadonlyArray1<'py, i64>,
    natoms: PyReadonlyArray1<'py, i64>,
    max_atoms_per_rank: i64,
    max_atoms_per_pack: i64,
    min_atoms: i64,
    max_num_samples_per_batch: i64,
) -> PyResult<(Vec<Vec<i64>>, i64, i64)> {
    let ord = order.as_slice()?;
    let nat = natoms.as_slice()?;
    Ok(py.allow_threads(|| {
        index_kernels::prepare_batches_greedy(
            ord,
            nat,
            max_atoms_per_rank,
            max_atoms_per_pack,
            min_atoms,
            max_num_samples_per_batch,
        )
    }))
}

#[pymodule]
fn _chi_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(niggli_reduce_cell, m)?)?;
    m.add_function(wrap_pyfunction!(niggli_reduce_cells_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ffd_binpack, m)?)?;
    m.add_function(wrap_pyfunction!(build_pack_layout, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_permutation, m)?)?;
    m.add_function(wrap_pyfunction!(shuffle_index_and_payload_i32, m)?)?;
    m.add_function(wrap_pyfunction!(shuffle_index_and_payload_i64, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_offsets_i32, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_offsets_i64, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_batches_greedy, m)?)?;
    Ok(())
}
