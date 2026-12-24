//! The merge: `W += scale · (B @ A)` on one dequantized `[n_out, n_in]` matrix.

/// One target's low-rank pair, row-major f32: `a` is `[rank, n_in]`, `b` is `[n_out, rank]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraPair {
    pub rank: usize,
    pub n_in: usize,
    pub n_out: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraPair {
    /// `B @ A` is exactly zero (PEFT initialises `B` to zeros, so an untrained adapter is
    /// this): the base tensor is kept as it is, packed.
    pub fn is_zero(&self) -> bool {
        self.a.iter().all(|v| *v == 0.0) || self.b.iter().all(|v| *v == 0.0)
    }

    /// `w[o][i] += scale · Σ_k b[o][k] · a[k][i]` over the `[n_out, n_in]` matrix `w`. An
    /// element whose delta is exactly zero is not touched (so `-0.0` stays `-0.0`).
    pub fn merge_into(&self, w: &mut [f32], scale: f32) {
        debug_assert_eq!(w.len(), self.n_out * self.n_in, "merge target size");
        let mut delta = vec![0.0f32; self.n_in];
        for (o, row) in w.chunks_exact_mut(self.n_in).enumerate() {
            delta.fill(0.0);
            let b_row = &self.b[o * self.rank..(o + 1) * self.rank];
            for (k, &bk) in b_row.iter().enumerate() {
                if bk == 0.0 {
                    continue;
                }
                let a_row = &self.a[k * self.n_in..(k + 1) * self.n_in];
                for (d, &ak) in delta.iter_mut().zip(a_row) {
                    *d += bk * ak;
                }
            }
            for (wi, &d) in row.iter_mut().zip(&delta) {
                let d = scale * d;
                if d != 0.0 {
                    *wi += d;
                }
            }
        }
    }

    /// Bytes the merged tensor takes at `bytes_per_weight` (4 as f32 on the CPU, where a
    /// 1-bit `Q1_0` matrix grows ~28x and a `Q8_0` one ~3.8x; 2 for an F16 GPU upload).
    pub fn merged_bytes(&self, bytes_per_weight: u64) -> u64 {
        (self.n_out * self.n_in) as u64 * bytes_per_weight
    }
}
