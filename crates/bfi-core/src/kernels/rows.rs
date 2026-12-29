//! `get_rows`: embedding lookup straight from packed weights.
//! `out[t, e] = W[ids[t], e]`, one lane per output element, for every weight format
//! (`W` = [`super::bytes::Q1_0Words`], `Q8_0Words`, `F16Words`, `F32Words`, native `Q4KWords` and `Q6KWords`).

use cubecl::prelude::*;

use super::bytes::PackedRead;

#[cube(launch_unchecked)]
pub fn get_rows<W: PackedRead>(w: &Array<u32>, ids: &Array<u32>, out: &mut Array<f32>, n_embd: u32, total: u32) {
    let gid = CUBE_POS_X * 64u32 + UNIT_POS;
    if gid < total {
        let row = ids[usize::cast_from(gid / n_embd)];
        out[usize::cast_from(gid)] = W::at(w, row, gid % n_embd, n_embd);
    }
}
