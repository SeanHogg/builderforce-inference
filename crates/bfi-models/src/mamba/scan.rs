//! The two causal operations walk tokens in their original order. All projections
//! are row-independent. Each channel owns [oldest .. newest input, SSM cells].
use super::*;

impl Layer {
    pub(super) fn mix(&self, c: &Config, b: &dyn Backend, norm: &Tensor, memory: &mut [f32]) -> Result<Tensor> {
        let rows = norm.shape[0];
        let stride = c.conv - 1 + c.state;
        ensure!(memory.len() == c.inner * stride, "mamba: invalid state size");
        let xz = b.matmul_q(&self.input, norm)?;
        let xz = xz.as_f32()?;
        let mut x = Vec::with_capacity(rows * c.inner);
        let kernel = self.kernel.as_f32()?;
        let bias = self.bias.as_f32()?;
        for row in xz.chunks_exact(2 * c.inner) {
            for (i, channel) in memory.chunks_exact_mut(stride).enumerate() {
                let weights = &kernel[i * c.conv..(i + 1) * c.conv];
                let tail = &mut channel[..c.conv - 1];
                x.push(convolve(tail, weights, row[i]) + bias[i]);
            }
        }
        let x = b.silu(&Tensor::f32(vec![rows, c.inner], x))?;
        let features = b.matmul_q(&self.x, &x)?;
        let features = features.as_f32()?;
        let cols = c.rank + 2 * c.state;
        let low = features.chunks_exact(cols).flat_map(|r| r[..c.rank].iter().copied()).collect();
        let mut dt = b.matmul_q(&self.dt, &Tensor::f32(vec![rows, c.rank], low))?;
        let bias = self.dt_bias.as_f32()?;
        for row in dt.as_f32_mut()?.chunks_exact_mut(c.inner) {
            for (v, d) in row.iter_mut().zip(bias) {
                *v += d;
            }
        }
        let dt = b.softplus(&dt)?;
        let (x, dt) = (x.as_f32()?, dt.as_f32()?);
        let (a, d) = (self.a.as_f32()?, self.d.as_f32()?);
        let mut y = Vec::with_capacity(x.len());
        let mut gate = Vec::with_capacity(x.len());
        for (t, row) in features.chunks_exact(cols).enumerate() {
            let (input, output) = row[c.rank..].split_at(c.state);
            let offset = t * c.inner;
            gate.extend_from_slice(&xz[2 * offset + c.inner..2 * offset + 2 * c.inner]);
            for (i, channel) in memory.chunks_exact_mut(stride).enumerate() {
                let cells = &mut channel[c.conv - 1..];
                let decay = &a[i * c.state..(i + 1) * c.state];
                let value = x[offset + i];
                let result = scan(cells, decay, input, output, dt[offset + i], value);
                y.push(result + d[i] * value);
            }
        }
        let gate = b.silu(&Tensor::f32(vec![rows, c.inner], gate))?;
        for (value, z) in y.iter_mut().zip(gate.as_f32()?) {
            *value *= z;
        }
        b.matmul_q(&self.output, &Tensor::f32(vec![rows, c.inner], y))
    }
}

fn convolve(history: &mut [f32], weights: &[f32], value: f32) -> f32 {
    let past: f32 = history.iter().zip(weights).map(|(x, w)| x * w).sum();
    if !history.is_empty() {
        history.copy_within(1.., 0);
        history[history.len() - 1] = value;
    }
    past + value * weights[history.len()]
}

// GGUF stores A already transformed to negative decay rates.
fn scan(cells: &mut [f32], a: &[f32], input: &[f32], output: &[f32], dt: f32, x: f32) -> f32 {
    let mut result = 0.0;
    for i in 0..cells.len() {
        cells[i] = cells[i] * (dt * a[i]).exp() + (dt * x) * input[i];
        result += cells[i] * output[i];
    }
    result
}

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn regression_causal_tail_uses_oldest_weight_first() {
        let mut tail = [2.0, 3.0];
        assert_eq!(convolve(&mut tail, &[1.0, 2.0, 4.0], 5.0), 28.0);
        assert_eq!(tail, [3.0, 5.0]);
        assert_eq!(convolve(&mut [], &[2.0], 4.0), 8.0);
    }

    #[test]
    fn regression_selective_state_decays_before_adding_new_input() {
        let mut cells = [4.0, 1.0];
        let a = [-std::f32::consts::LN_2, 0.0];
        let y = scan(&mut cells, &a, &[2.0, -1.0], &[1.0, 2.0], 1.0, 3.0);
        assert_eq!(cells, [8.0, -2.0]);
        assert_eq!(y, 4.0);
    }
}
