// SPDX-License-Identifier: Apache-2.0
//
// Bit-for-bit exact SplitMix64 8192-bucket parallel permutation, payload-fused
// shuffle, and two-pass greedy atom-budget offset packing matching
// `chi.data.index_kernels` and `chi.data.batch_sampler._prepare_batches`.

use rayon::prelude::*;

pub const SHUFFLE_BUCKETS: usize = 8192;
const SHUFFLE_SEED_XOR: u64 = 0xD1B5_4A32_D192_ED03;

#[inline(always)]
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Compute exact ascending-order bucket scatter offsets across parallel chunks.
/// Each thread counts its contiguous slice of `buckets`, then prefix-sums across
/// chunks so that writing chunks in parallel places every index `i` at the EXACT
/// same slot as a sequential scatter `0..n`.
fn parallel_bucket_counts(buckets: &[u16], num_buckets: usize) -> (Vec<i64>, Vec<Vec<usize>>, usize) {
    let n = buckets.len();
    let n_threads = rayon::current_num_threads().max(1);
    let chunk_size = ((n + n_threads - 1) / n_threads).max(65_536);
    let num_chunks = (n + chunk_size - 1) / chunk_size;

    let chunk_hists: Vec<Vec<usize>> = (0..num_chunks)
        .into_par_iter()
        .map(|c| {
            let lo = c * chunk_size;
            let hi = (lo + chunk_size).min(n);
            let mut h = vec![0usize; num_buckets];
            for &b in &buckets[lo..hi] {
                h[b as usize] += 1;
            }
            h
        })
        .collect();

    let mut offsets = vec![0i64; num_buckets + 1];
    let mut chunk_starts: Vec<Vec<usize>> = vec![vec![0usize; num_buckets]; num_chunks];
    let mut running: usize = 0;
    for b in 0..num_buckets {
        offsets[b] = running as i64;
        for c in 0..num_chunks {
            chunk_starts[c][b] = running;
            running += chunk_hists[c][b];
        }
    }
    offsets[num_buckets] = running as i64;
    (offsets, chunk_starts, chunk_size)
}

#[derive(Copy, Clone)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *mut T {
        self.0
    }
}

/// Bit-exact replica of `chi.data.index_kernels._parallel_permutation`.
pub fn parallel_permutation(n: usize, seed: u64) -> Vec<i64> {
    if n <= 1 {
        return (0..n as i64).collect();
    }
    let p = SHUFFLE_BUCKETS as u64;

    let mut buckets = vec![0u16; n];
    buckets.par_iter_mut().enumerate().for_each(|(i, slot)| {
        *slot = (splitmix64(seed ^ splitmix64(i as u64)) % p) as u16;
    });

    let (offsets, chunk_starts, chunk_size) = parallel_bucket_counts(&buckets, SHUFFLE_BUCKETS);

    let mut out = vec![0i64; n];
    let out_ptr = SyncPtr(out.as_mut_ptr());
    let num_chunks = chunk_starts.len();

    (0..num_chunks).into_par_iter().for_each(|c| {
        let lo = c * chunk_size;
        let hi = (lo + chunk_size).min(n);
        let mut cursor = chunk_starts[c].clone();
        let ptr = out_ptr.ptr();
        for i in lo..hi {
            let b = buckets[i] as usize;
            let pos = cursor[b];
            cursor[b] = pos + 1;
            unsafe {
                *ptr.add(pos) = i as i64;
            }
        }
    });
    drop(buckets);

    let s2 = seed ^ SHUFFLE_SEED_XOR;
    let out_ptr2 = SyncPtr(out.as_mut_ptr());
    (0..SHUFFLE_BUCKETS).into_par_iter().for_each(|b| {
        let lo = offsets[b] as usize;
        let hi = offsets[b + 1] as usize;
        let len = hi - lo;
        if len <= 1 {
            return;
        }
        let bseed = s2 ^ splitmix64(b as u64);
        let ptr = out_ptr2.ptr();
        for k in (1..len).rev() {
            let r = splitmix64(bseed ^ (k as u64));
            let j = lo + (r % ((k + 1) as u64)) as usize;
            let kk = lo + k;
            unsafe {
                let tmp = *ptr.add(kk);
                *ptr.add(kk) = *ptr.add(j);
                *ptr.add(j) = tmp;
            }
        }
    });

    out
}

/// Bit-exact replica of `chi.data.index_kernels._shuffle_index_and_payload`
/// for arbitrary Copy payload element type (e.g. i32 or i64).
pub fn shuffle_index_and_payload<T: Copy + Default + Send + Sync>(
    payload: &[T],
    seed: u64,
) -> (Vec<i64>, Vec<T>) {
    let n = payload.len();
    if n <= 1 {
        return ((0..n as i64).collect(), payload.to_vec());
    }
    let p = SHUFFLE_BUCKETS as u64;

    let mut buckets = vec![0u16; n];
    buckets.par_iter_mut().enumerate().for_each(|(i, slot)| {
        *slot = (splitmix64(seed ^ splitmix64(i as u64)) % p) as u16;
    });

    let (offsets, chunk_starts, chunk_size) = parallel_bucket_counts(&buckets, SHUFFLE_BUCKETS);

    let mut order = vec![0i64; n];
    let mut pay_out = vec![T::default(); n];
    let ord_ptr = SyncPtr(order.as_mut_ptr());
    let pay_ptr = SyncPtr(pay_out.as_mut_ptr());
    let num_chunks = chunk_starts.len();

    (0..num_chunks).into_par_iter().for_each(|c| {
        let lo = c * chunk_size;
        let hi = (lo + chunk_size).min(n);
        let mut cursor = chunk_starts[c].clone();
        let op = ord_ptr.ptr();
        let pp = pay_ptr.ptr();
        for i in lo..hi {
            let b = buckets[i] as usize;
            let pos = cursor[b];
            cursor[b] = pos + 1;
            unsafe {
                *op.add(pos) = i as i64;
                *pp.add(pos) = *payload.get_unchecked(i);
            }
        }
    });
    drop(buckets);

    let s2 = seed ^ SHUFFLE_SEED_XOR;
    let ord_ptr2 = SyncPtr(order.as_mut_ptr());
    let pay_ptr2 = SyncPtr(pay_out.as_mut_ptr());
    (0..SHUFFLE_BUCKETS).into_par_iter().for_each(|b| {
        let lo = offsets[b] as usize;
        let hi = offsets[b + 1] as usize;
        let len = hi - lo;
        if len <= 1 {
            return;
        }
        let bseed = s2 ^ splitmix64(b as u64);
        let op = ord_ptr2.ptr();
        let pp = pay_ptr2.ptr();
        for k in (1..len).rev() {
            let r = splitmix64(bseed ^ (k as u64));
            let j = lo + (r % ((k + 1) as u64)) as usize;
            let kk = lo + k;
            unsafe {
                let o = *op.add(kk);
                *op.add(kk) = *op.add(j);
                *op.add(j) = o;
                let pv = *pp.add(kk);
                *pp.add(kk) = *pp.add(j);
                *pp.add(j) = pv;
            }
        }
    });

    (order, pay_out)
}

/// Bit-exact replica of `chi.data.index_kernels._greedy_offsets`.
/// Returns `(flat_index_opt, offsets, samples_capped)`: when `flat_index_opt`
/// is `None`, the kept batches are contiguous and the caller reuses `kept_order`
/// zero-copy.
pub fn greedy_offsets<T: Copy + Default>(
    kept_order: &[T],
    kept_natoms: &[i64],
    budget: i64,
    cap: i64,
    min_atoms: i64,
) -> (Option<Vec<T>>, Vec<i64>, i64) {
    let m = kept_natoms.len();
    if m == 0 {
        return (None, vec![0i64], 0);
    }

    // Pass 1: count kept batches + cap closures.
    let mut num_batches: usize = 0;
    let mut samples_capped: i64 = 0;
    let mut cur_count: i64 = 0;
    let mut cur_sum: i64 = 0;
    for &atoms in kept_natoms {
        let cap_hit = cur_count >= cap;
        let budget_hit = cur_count > 0 && cur_sum + atoms > budget;
        if cap_hit || budget_hit {
            if cap_hit {
                samples_capped += 1;
            }
            if cur_sum >= min_atoms {
                num_batches += 1;
            }
            cur_count = 1;
            cur_sum = atoms;
        } else {
            cur_count += 1;
            cur_sum += atoms;
        }
    }
    if cur_count > 0 && cur_sum >= min_atoms {
        num_batches += 1;
    }

    if num_batches == 0 {
        return (None, vec![0i64], samples_capped);
    }

    // Pass 2: record [start, stop) bounds and CSR offsets.
    let mut starts = vec![0usize; num_batches];
    let mut stops = vec![0usize; num_batches];
    let mut offsets = vec![0i64; num_batches + 1];
    let mut k: usize = 0;
    let mut cur_start: usize = 0;
    cur_count = 0;
    cur_sum = 0;
    for (i, &atoms) in kept_natoms.iter().enumerate() {
        let cap_hit = cur_count >= cap;
        let budget_hit = cur_count > 0 && cur_sum + atoms > budget;
        if cap_hit || budget_hit {
            if cur_sum >= min_atoms {
                starts[k] = cur_start;
                stops[k] = i;
                offsets[k + 1] = offsets[k] + (i - cur_start) as i64;
                k += 1;
            }
            cur_start = i;
            cur_count = 1;
            cur_sum = atoms;
        } else {
            cur_count += 1;
            cur_sum += atoms;
        }
    }
    if cur_count > 0 && cur_sum >= min_atoms {
        starts[k] = cur_start;
        stops[k] = m;
        offsets[k + 1] = offsets[k] + (m - cur_start) as i64;
    }

    // Check contiguity: if no batches were dropped by min_atoms, caller reuses kept_order zero-copy.
    let mut contiguous = starts[0] == 0 && stops[num_batches - 1] == m;
    if contiguous {
        for i in 1..num_batches {
            if starts[i] != stops[i - 1] {
                contiguous = false;
                break;
            }
        }
    }
    if contiguous {
        return (None, offsets, samples_capped);
    }

    // Compact dropped gaps into contiguous CSR flat_index.
    let total = offsets[num_batches] as usize;
    let mut flat = vec![T::default(); total];
    for i in 0..num_batches {
        let dst_lo = offsets[i] as usize;
        let dst_hi = offsets[i + 1] as usize;
        flat[dst_lo..dst_hi].copy_from_slice(&kept_order[starts[i]..stops[i]]);
    }
    (Some(flat), offsets, samples_capped)
}

/// Bit-exact replica of `ToolkitBatchSampler._prepare_batches` greedy pass
/// given an already-ordered sequence of `(order, natoms)`.
pub fn prepare_batches_greedy(
    order: &[i64],
    natoms: &[i64],
    max_atoms_per_rank: i64,
    max_atoms_per_pack: i64,
    min_atoms: i64,
    max_num_samples_per_batch: i64,
) -> (Vec<Vec<i64>>, i64, i64) {
    let mut batches: Vec<Vec<i64>> = Vec::new();
    let mut cur_batch: Vec<i64> = Vec::new();
    let mut cur_atoms: i64 = 0;
    let mut samples_filtered: i64 = 0;
    let mut samples_capped: i64 = 0;

    for (&idx, &atoms) in order.iter().zip(natoms.iter()) {
        if atoms <= 0 {
            continue;
        }
        if atoms > max_atoms_per_pack {
            samples_filtered += 1;
            continue;
        }
        let cap_hit = (cur_batch.len() as i64) >= max_num_samples_per_batch;
        let budget_hit = !cur_batch.is_empty() && cur_atoms + atoms > max_atoms_per_rank;
        if cap_hit || budget_hit {
            if cap_hit {
                samples_capped += 1;
            }
            if cur_atoms >= min_atoms {
                batches.push(cur_batch);
            }
            cur_batch = vec![idx];
            cur_atoms = atoms;
        } else {
            cur_batch.push(idx);
            cur_atoms += atoms;
        }
    }
    if !cur_batch.is_empty() && cur_atoms >= min_atoms {
        batches.push(cur_batch);
    }

    (batches, samples_filtered, samples_capped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutation_is_bijection_and_deterministic() {
        let p1 = parallel_permutation(25_000, 12345);
        let p2 = parallel_permutation(25_000, 12345);
        assert_eq!(p1, p2);
        let mut sorted = p1.clone();
        sorted.sort_unstable();
        let expected: Vec<i64> = (0..25_000).collect();
        assert_eq!(sorted, expected);
    }

    #[test]
    fn shuffle_payload_stays_aligned() {
        let payload: Vec<i32> = (0..10_000).map(|i| (i * 7 + 3) % 350).collect();
        let (order, pay_shuf) = shuffle_index_and_payload(&payload, 99);
        for (k, &idx) in order.iter().enumerate() {
            assert_eq!(pay_shuf[k], payload[idx as usize]);
        }
    }

    #[test]
    fn greedy_offsets_compacts_when_min_atoms_drops() {
        let order: Vec<i32> = vec![10, 11, 12, 13, 14];
        let natoms: Vec<i64> = vec![3, 8, 2, 9, 9];
        // budget=10, cap=10, min_atoms=5:
        // [3] -> next 8 would exceed 10 -> close [3] (sum=3 < 5, dropped)
        // [8, 2] -> sum=10 -> next 9 exceeds -> keep [8, 2] (indices 11, 12)
        // [9] -> next 9 exceeds -> keep [9] (index 13)
        // [9] -> keep [9] (index 14)
        let (flat, offsets, capped) = greedy_offsets(&order, &natoms, 10, 10, 5);
        assert_eq!(capped, 0);
        assert_eq!(offsets, vec![0, 2, 3, 4]);
        assert_eq!(flat.unwrap(), vec![11, 12, 13, 14]);
    }
}
