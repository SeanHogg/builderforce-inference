//! Measurement only (Linux): a sequence state's bytes, and what the process has mapped and
//! resident, for the state of every layer ("both") and the state by layer kind ("kind").
use std::sync::Arc;

fn status(key: &str) -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = text.lines().find(|l| l.starts_with(key)).unwrap();
    line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 1024
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let n_ctx: usize = args[3].parse()?;
    let file = bfi_gguf::GgufFile::open(&args[1])?;
    let model = bfi_models::load_model(&file, Arc::new(bfi_core::CpuBackend))?;
    let layout = bfi_models::StateLayout { n_ctx, ..model.state_layout() };
    let (mapped, resident) = (status("VmSize"), status("VmRSS"));
    let mut state = match args[2].as_str() {
        "both" => bfi_models::SeqState::allocate(&layout),
        _ => model.new_state(n_ctx)?,
    };
    let (mapped2, resident2) = (status("VmSize"), status("VmRSS"));
    let tokens: Vec<u32> = [9707u32, 11, 1879, 0].into_iter().cycle().take(512).collect();
    let pos: Vec<i32> = (0..512).collect();
    let logits = model.forward(&tokens, &pos, &mut state)?;
    let sum = logits.values.iter().fold(0u64, |h, v| h.rotate_left(5) ^ v.to_bits() as u64);
    println!(
        "STATE {} layers {} recurrent {} kv {:?} n_ctx {n_ctx} trained {} | allocated {} mapped +{} resident +{} | after 512 tokens resident {} | logits {sum:x}",
        args[2], layout.n_layer, layout.n_recurrent, layout.kv_dtype, model.n_ctx(),
        state.snapshot_bytes(n_ctx), mapped2 - mapped, resident2.saturating_sub(resident), status("VmRSS"),
    );
    Ok(())
}
