// SPDX-License-Identifier: Apache-2.0
//
// Exact First-Fit Decreasing (FFD) bin-packing and packed layout construction
// matching `chi.data.packing._first_fit_decreasing_binpack` and `pack_batch`.

/// Exact FFD bin-packing matching `packing.py`:
/// sorts `0..sizes.len()` by `(-sizes[idx], idx)` and places each item into
/// the first bin with `remaining >= size`.
pub fn ffd_binpack(sizes: &[i64], max_bin_size: i64) -> Vec<Vec<usize>> {
    let n = sizes.len();
    let mut sorted_indices: Vec<usize> = (0..n).collect();
    sorted_indices.sort_unstable_by(|&a, &b| sizes[b].cmp(&sizes[a]).then_with(|| a.cmp(&b)));

    let mut bins: Vec<Vec<usize>> = Vec::new();
    let mut bin_remaining: Vec<i64> = Vec::new();

    for sample_idx in sorted_indices {
        let size = sizes[sample_idx];
        let mut placed = false;
        for (bin_idx, remaining) in bin_remaining.iter_mut().enumerate() {
            if *remaining >= size {
                bins[bin_idx].push(sample_idx);
                *remaining -= size;
                placed = true;
                break;
            }
        }
        if !placed {
            bins.push(vec![sample_idx]);
            bin_remaining.push(max_bin_size - size);
        }
    }

    bins
}

pub struct PackLayout {
    pub num_packs: usize,
    pub raw_num_packs: usize,
    pub sample_id: Vec<i64>,            // num_packs * max_atoms_per_pack
    pub atom_mask: Vec<bool>,           // num_packs * max_atoms_per_pack
    pub packed_to_flat: Vec<i64>,       // num_packs * max_atoms_per_pack
    pub flat_to_packed: Vec<i64>,       // num_nodes
    pub overflow_dropped: Vec<i64>,     // sorted unique sample indices dropped on fixed_num_packs overflow
}

/// Perform exact FFD packing on `kept_samples` and materialize all four dense
/// packing index tensors in one contiguous pass.
pub fn build_pack_layout(
    natoms: &[i64],
    batch_ptr: &[i64],
    kept_samples: &[i64],
    max_atoms_per_pack: usize,
    fixed_num_packs: Option<usize>,
    num_nodes: usize,
) -> PackLayout {
    let kept_sizes: Vec<i64> = kept_samples.iter().map(|&s| natoms[s as usize]).collect();
    let local_packs = ffd_binpack(&kept_sizes, max_atoms_per_pack as i64);
    let raw_num_packs = local_packs.len();

    let mut packs: Vec<Vec<usize>> = local_packs
        .into_iter()
        .map(|p| p.into_iter().map(|j| kept_samples[j] as usize).collect())
        .collect();

    let mut overflow_dropped: Vec<i64> = Vec::new();
    let num_packs = match fixed_num_packs {
        Some(fixed) => {
            if packs.len() > fixed {
                for pack in &packs[fixed..] {
                    for &s in pack {
                        overflow_dropped.push(s as i64);
                    }
                }
                overflow_dropped.sort_unstable();
                overflow_dropped.dedup();
                packs.truncate(fixed);
            }
            fixed
        }
        None => packs.len(),
    };

    let total_slots = num_packs * max_atoms_per_pack;
    let mut sample_id = vec![-1i64; total_slots];
    let mut atom_mask = vec![false; total_slots];
    let mut packed_to_flat = vec![-1i64; total_slots];
    let mut flat_to_packed = vec![-1i64; num_nodes];

    for (pack_idx, pack) in packs.iter().enumerate() {
        let pack_base = pack_idx * max_atoms_per_pack;
        let mut offset = 0usize;
        for &s_idx in pack {
            let n_atoms = natoms[s_idx] as usize;
            let node_start = batch_ptr[s_idx] as usize;
            let dst_start = pack_base + offset;
            let s_val = s_idx as i64;
            for k in 0..n_atoms {
                let dst = dst_start + k;
                let src = node_start + k;
                sample_id[dst] = s_val;
                atom_mask[dst] = true;
                packed_to_flat[dst] = src as i64;
                flat_to_packed[src] = dst as i64;
            }
            offset += n_atoms;
        }
    }

    PackLayout {
        num_packs,
        raw_num_packs,
        sample_id,
        atom_mask,
        packed_to_flat,
        flat_to_packed,
        overflow_dropped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_upstream_test_2_3_4_pack5() {
        let natoms = [2, 3, 4];
        let ptr = [0, 2, 5, 9];
        let kept = [0, 1, 2];
        let layout = build_pack_layout(&natoms, &ptr, &kept, 5, None, 9);
        assert_eq!(layout.num_packs, 2);
        assert_eq!(layout.sample_id, vec![2, 2, 2, 2, -1, 1, 1, 1, 0, 0]);
        assert_eq!(layout.packed_to_flat, vec![5, 6, 7, 8, -1, 2, 3, 4, 0, 1]);
        assert_eq!(layout.flat_to_packed, vec![8, 9, 5, 6, 7, 0, 1, 2, 3]);
        assert!(layout.overflow_dropped.is_empty());
    }

    #[test]
    fn matches_overflow_drop() {
        let natoms = [4, 4, 4];
        let ptr = [0, 4, 8, 12];
        let kept = [0, 1, 2];
        let layout = build_pack_layout(&natoms, &ptr, &kept, 4, Some(2), 12);
        assert_eq!(layout.num_packs, 2);
        assert_eq!(layout.raw_num_packs, 3);
        assert_eq!(layout.overflow_dropped, vec![2]);
        assert_eq!(layout.sample_id, vec![0, 0, 0, 0, 1, 1, 1, 1]);
    }
}
