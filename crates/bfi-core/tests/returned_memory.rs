//! Memory that was freed goes back to the system when it is told to. A process of its own: what
//! is measured is the whole process's, and what one block's end does to glibc stays.
#![cfg(all(target_os = "linux", target_env = "gnu"))]

const MIB: usize = 1 << 20;
/// About a projection of an expert.
const BLOCK: usize = 3 * MIB;
const THREADS: usize = 4;
/// Of each thread: 192 MiB together.
const BLOCKS: usize = 16;

/// The memory of this process that is in RAM.
fn resident() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:")).expect("a figure for it");
    line.trim().trim_end_matches("kB").trim_end().parse::<usize>().unwrap() * 1024
}

#[test]
fn blocks_freed_between_others_go_back_to_the_system() {
    // From here on glibc takes smaller blocks from its heaps.
    drop(std::hint::black_box(vec![1u8; 16 * MIB]));
    let fill = || (0..BLOCKS).map(|_| std::hint::black_box(vec![1u8; BLOCK])).collect::<Vec<_>>();
    let filled: Vec<Vec<Vec<u8>>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS).map(|_| scope.spawn(fill)).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    let full = resident();

    // One in eight stays, the last one of each thread among them.
    let (mut kept, mut freed) = (Vec::new(), 0);
    for (i, block) in filled.into_iter().flat_map(|blocks| blocks.into_iter().enumerate()) {
        if i % 8 == 7 {
            kept.push(block);
        } else {
            freed += block.len();
        }
    }
    let before = resident();
    bfi_core::return_freed_memory();
    let after = resident();
    let said = format!("{} MiB full, {} freed: {} before the call and {} after it", full / MIB, freed / MIB, before / MIB, after / MIB);
    assert!(full.saturating_sub(after) >= freed / 4 * 3, "{said}");
    assert!(kept.iter().all(|block| block.iter().all(|&byte| byte == 1)), "the others are whole");
}
