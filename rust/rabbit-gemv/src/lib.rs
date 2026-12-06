//! Optional high-throughput GEMV helpers for Rabbit experiments.
//!
//! The production engine stays pure C (`src/moe.c`, `src/forward_v2.c`).
//! This crate is for:
//! - micro-benchmarks against the C fused int4 path
//! - parallel expert matmuls (rayon) on multi-core hosts
//! - a future thin FFI layer if we choose to link Rust kernels optionally

use rayon::prelude::*;

/// Group size matching `RABBIT_INT4_GROUP` in the C engine.
pub const INT4_GROUP: usize = 32;

/// Dense f32 GEMV: y = W x, W is row-major `[out_dim, in_dim]`.
pub fn gemv_f32(w: &[f32], x: &[f32], y: &mut [f32], out_dim: usize, in_dim: usize) {
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);
    assert!(w.len() >= out_dim * in_dim);

    y.par_iter_mut().enumerate().for_each(|(o, yo)| {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut sum = 0.0f32;
        let mut i = 0;
        while i + 3 < in_dim {
            sum += row[i] * x[i]
                + row[i + 1] * x[i + 1]
                + row[i + 2] * x[i + 2]
                + row[i + 3] * x[i + 3];
            i += 4;
        }
        while i < in_dim {
            sum += row[i] * x[i];
            i += 1;
        }
        *yo = sum;
    });
}

/// Bytes needed for grouped int4 packing of `n` floats (matches C layout idea:
/// per-group scale (f32) + packed nibbles).
pub fn int4_grouped_nbytes(n: usize) -> usize {
    let groups = (n + INT4_GROUP - 1) / INT4_GROUP;
    let packed = (n + 1) / 2;
    groups * 4 + packed
}

/// Dequant + dot for one int4-grouped row against `x`.
/// Layout per group: `scale: f32` then `INT4_GROUP/2` bytes of packed nibbles
/// (low nibble first). Scales are stored contiguously for all groups, then
/// packed data — simplified experimental layout for parity experiments.
///
/// For production parity with C `rabbit_gemv_int4_grouped`, prefer the C path.
pub fn gemv_int4_grouped_experimental(
    packed: &[u8],
    x: &[f32],
    y: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);

    let groups_per_row = (in_dim + INT4_GROUP - 1) / INT4_GROUP;
    let scales_bytes = groups_per_row * 4;
    let packed_row = (in_dim + 1) / 2;
    let row_bytes = scales_bytes + packed_row;

    y.par_iter_mut().enumerate().for_each(|(o, yo)| {
        let base = o * row_bytes;
        if base + row_bytes > packed.len() {
            *yo = 0.0;
            return;
        }
        let row = &packed[base..base + row_bytes];
        let mut sum = 0.0f32;
        for g in 0..groups_per_row {
            let scale = f32::from_le_bytes(row[g * 4..g * 4 + 4].try_into().unwrap());
            let start = g * INT4_GROUP;
            let end = (start + INT4_GROUP).min(in_dim);
            let pack_off = scales_bytes + start / 2;
            let mut i = start;
            let mut pi = pack_off;
            while i < end {
                let byte = row[pi];
                let n0 = (byte & 0x0f) as i8;
                let q0 = if n0 > 7 { n0 - 16 } else { n0 };
                sum += scale * (q0 as f32) * x[i];
                i += 1;
                if i < end {
                    let n1 = (byte >> 4) as i8;
                    let q1 = if n1 > 7 { n1 - 16 } else { n1 };
                    sum += scale * (q1 as f32) * x[i];
                    i += 1;
                }
                pi += 1;
            }
        }
        *yo = sum;
    });
}

/// Run several independent f32 GEMVs (e.g. top-k experts) in parallel.
/// Each item is `(W, x, out_dim, in_dim)` → returns vec of y buffers.
pub fn parallel_expert_gemv_f32(
    experts: &[(Vec<f32>, Vec<f32>, usize, usize)],
) -> Vec<Vec<f32>> {
    experts
        .par_iter()
        .map(|(w, x, out_dim, in_dim)| {
            let mut y = vec![0.0f32; *out_dim];
            gemv_f32(w, x, &mut y, *out_dim, *in_dim);
            y
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemv_identity() {
        let in_dim = 4;
        let out_dim = 2;
        // rows: [1,0,0,0], [0,1,0,0]
        let w = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let x = vec![3.0, 4.0, 5.0, 6.0];
        let mut y = vec![0.0; out_dim];
        gemv_f32(&w, &x, &mut y, out_dim, in_dim);
        assert!((y[0] - 3.0).abs() < 1e-5);
        assert!((y[1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn parallel_experts_runs() {
        let w = vec![1.0f32, 0.0, 0.0, 1.0];
        let x = vec![2.0f32, 3.0];
        let experts = vec![
            (w.clone(), x.clone(), 2usize, 2usize),
            (w, x, 2, 2),
        ];
        let outs = parallel_expert_gemv_f32(&experts);
        assert_eq!(outs.len(), 2);
        assert!((outs[0][0] - 2.0).abs() < 1e-5);
    }
}
