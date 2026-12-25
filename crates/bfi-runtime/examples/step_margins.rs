//! Measurement only: at every greedy step the two most likely tokens and how far apart their
//! logits are. `step_margins <gguf> <prompt>`; `BFI_SIMD=scalar` runs the scalar kernels.
use std::sync::Arc;

use bfi_core::CpuBackend;
use bfi_gguf::GgufFile;
use bfi_models::{load_model, SeqState};
use bfi_runtime::Tokenizer;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let file = GgufFile::open(std::path::Path::new(&args[1]))?;
    let tokenizer = Tokenizer::from_header(file.header())?;
    let input = tokenizer.encode(&args[2].replace("\\n", "\n"), true)?;
    let model = load_model(&file, Arc::new(CpuBackend))?;
    let mut layout = model.state_layout();
    layout.n_ctx = input.len() + 32;
    let mut state = SeqState::allocate(&layout);
    println!("prompt {} tokens {input:?}", input.len());
    let pos: Vec<i32> = (0..input.len() as i32).collect();
    let mut logits = model.forward(&input, &pos, &mut state)?;
    let mut said = Vec::new();
    for step in 0..32 {
        let v = logits.as_slice();
        let mut top: Vec<u32> = (0..v.len() as u32).collect();
        top.select_nth_unstable_by(1, |&a, &b| v[b as usize].total_cmp(&v[a as usize]));
        let [first, second] = [top[0], top[1]];
        println!(
            "STEP {step} {first} {:?} {} | {second} {:?} {} | margin {}",
            tokenizer.decode(&[first])?, v[first as usize], tokenizer.decode(&[second])?, v[second as usize], v[first as usize] - v[second as usize],
        );
        said.push(first);
        logits = model.forward(&[first], &[(input.len() + step) as i32], &mut state)?;
    }
    println!("TEXT {:?}", tokenizer.decode(&said)?);
    Ok(())
}
