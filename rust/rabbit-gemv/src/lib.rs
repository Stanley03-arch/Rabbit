//! Optional high-throughput GEMV helpers for Rabbit experiments.
//!
//! Production engine stays pure C (`src/quant.c`, `src/moe.c`).
//! This crate mirrors the **C group-scaled int4 layout** so we can
//! add bit-exact parity tests and optional parallel acceleration later.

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

/// Bytes for one grouped-int4 matrix of `n` floats — matches
/// `rabbit_int4_grouped_nbytes` in C:
/// `4 + n_groups*4 + (n+1)/2` (u32 group_size + scales + packed).
pub fn int4_grouped_nbytes(n: usize, group_size: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let gs = if group_size == 0 { INT4_GROUP } else { group_size };
    let n_groups = (n + gs - 1) / gs;
    4 + n_groups * 4 + (n + 1) / 2
}

fn clamp_i(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

/// Pack f32 matrix into C-compatible grouped int4 blob.
/// Layout: `u32 group_size | f32 scales[n_groups] | u8 packed[(n+1)/2]`
/// with nibble bias +8 (same as `rabbit_pack_int4_grouped`).
pub fn pack_int4_grouped(src: &[f32], group_size: usize) -> Vec<u8> {
    let n = src.len();
    let gs = if group_size == 0 { INT4_GROUP } else { group_size };
    let n_groups = (n + gs - 1) / gs;
    let need = int4_grouped_nbytes(n, gs);
    let mut dst = vec![0u8; need];

    dst[0..4].copy_from_slice(&(gs as u32).to_le_bytes());
    // scales at offset 4
    for g in 0..n_groups {
        let start = g * gs;
        let end = (start + gs).min(n);
        let mut max_abs = 0.0f32;
        for &v in &src[start..end] {
            max_abs = max_abs.max(v.abs());
        }
        let scale = max_abs / 7.0 + 1e-8;
        let off = 4 + g * 4;
        dst[off..off + 4].copy_from_slice(&scale.to_le_bytes());
    }

    let packed_off = 4 + n_groups * 4;
    for i in (0..n).step_by(2) {
        let g0 = i / gs;
        let s0 = f32::from_le_bytes(dst[4 + g0 * 4..8 + g0 * 4].try_into().unwrap());
        let lo = clamp_i((src[i] / s0).round() as i32, -8, 7);
        let mut hi = 0i32;
        if i + 1 < n {
            let g1 = (i + 1) / gs;
            let s1 = f32::from_le_bytes(dst[4 + g1 * 4..8 + g1 * 4].try_into().unwrap());
            hi = clamp_i((src[i + 1] / s1).round() as i32, -8, 7);
        }
        dst[packed_off + i / 2] = ((lo + 8) as u8) | (((hi + 8) as u8) << 4);
    }
    dst
}

/// Fused int4-grouped GEMV matching C `rabbit_gemv_int4_grouped`:
/// one blob for the whole matrix `n = out_dim * in_dim`, row-major.
pub fn gemv_int4_grouped(w: &[u8], x: &[f32], y: &mut [f32], out_dim: usize, in_dim: usize) {
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);
    if w.len() < 4 {
        y.fill(0.0);
        return;
    }

    let group_size = u32::from_le_bytes(w[0..4].try_into().unwrap()) as usize;
    if group_size == 0 || group_size > 4096 {
        y.fill(0.0);
        return;
    }

    let n = out_dim * in_dim;
    let n_groups = (n + group_size - 1) / group_size;
    let scales_off = 4;
    let packed_off = 4 + n_groups * 4;
    if w.len() < packed_off + (n + 1) / 2 {
        y.fill(0.0);
        return;
    }

    // Row loop can be parallel; each row is independent.
    y.par_iter_mut().enumerate().for_each(|(o, yo)| {
        let base = o * in_dim;
        let mut sum = 0.0f32;
        let mut i = 0;
        while i + 1 < in_dim {
            let flat0 = base + i;
            let flat1 = flat0 + 1;
            let byte_i = flat0 / 2;
            let b = w[packed_off + byte_i];
            let q0 = (b & 0x0f) as i32 - 8;
            let q1 = ((b >> 4) & 0x0f) as i32 - 8;
            let s0 = f32::from_le_bytes(
                w[scales_off + (flat0 / group_size) * 4
                    ..scales_off + (flat0 / group_size) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let s1 = f32::from_le_bytes(
                w[scales_off + (flat1 / group_size) * 4
                    ..scales_off + (flat1 / group_size) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            sum += q0 as f32 * s0 * x[i];
            sum += q1 as f32 * s1 * x[i + 1];
            i += 2;
        }
        if i < in_dim {
            let flat = base + i;
            let byte_i = flat / 2;
            let b = w[packed_off + byte_i];
            let nibble = if flat & 1 == 1 {
                (b >> 4) & 0x0f
            } else {
                b & 0x0f
            };
            let q = nibble as i32 - 8;
            let s = f32::from_le_bytes(
                w[scales_off + (flat / group_size) * 4
                    ..scales_off + (flat / group_size) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            sum += q as f32 * s * x[i];
        }
        *yo = sum;
    });
}

/// Run several independent f32 GEMVs (e.g. top-k experts) in parallel.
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
        let w = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let x = vec![3.0, 4.0, 5.0, 6.0];
        let mut y = vec![0.0; out_dim];
        gemv_f32(&w, &x, &mut y, out_dim, in_dim);
        assert!((y[0] - 3.0).abs() < 1e-5);
        assert!((y[1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn int4_roundtrip_gemv_close() {
        let out_dim = 3;
        let in_dim = 8;
        let mut w_f = vec![0.0f32; out_dim * in_dim];
        for (i, v) in w_f.iter_mut().enumerate() {
            *v = (i as f32) * 0.1 - 0.5;
        }
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.25).collect();
        let mut y_ref = vec![0.0f32; out_dim];
        gemv_f32(&w_f, &x, &mut y_ref, out_dim, in_dim);

        let packed = pack_int4_grouped(&w_f, INT4_GROUP);
        assert_eq!(packed.len(), int4_grouped_nbytes(out_dim * in_dim, INT4_GROUP));

        let mut y_q = vec![0.0f32; out_dim];
        gemv_int4_grouped(&packed, &x, &mut y_q, out_dim, in_dim);

        for o in 0..out_dim {
            let err = (y_ref[o] - y_q[o]).abs();
            assert!(err < 0.5, "row {o}: ref={} q={} err={}", y_ref[o], y_q[o], err);
        }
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
