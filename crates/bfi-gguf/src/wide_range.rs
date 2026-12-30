//! The whole blocks of a file around a range of its bytes. A read past the system's file cache
//! takes nothing smaller, and goes to memory that starts on a block too.

/// Bytes of such a block: a memory page. It is a whole number of sectors of any usual drive
/// (512 or 4,096 bytes). A drive with larger ones refuses the read.
pub(crate) const BLOCK: u64 = 4096;

/// The most memory a [`crate::TensorReader`] needs to read `len` bytes, wherever they are in the
/// file and wherever that memory starts.
pub const fn read_room(len: u64) -> u64 {
    // Up to `BLOCK - 1` bytes come before the range, and as many are skipped in the memory.
    let widest = len.saturating_add(2 * BLOCK - 2) / BLOCK * BLOCK;
    widest.saturating_add(BLOCK)
}

/// Where the block with the byte `offset` starts, and how many of its bytes come before that one.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const fn block_of(offset: u64) -> (u64, usize) {
    let before = offset % BLOCK;
    (offset - before, before as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_room_holds_the_widest_blocks_around_a_range_and_an_address_off_by_one() {
        for len in [1, 2, 34, BLOCK - 1, BLOCK, BLOCK + 1, BLOCK + 2, 5 * BLOCK, 69_632] {
            let blocks = |before: u64| (before + len).div_ceil(BLOCK) * BLOCK;
            let widest = (0..BLOCK).map(blocks).max().unwrap();
            assert_eq!(read_room(len), widest + BLOCK, "{len}");
        }
        assert_eq!(read_room(u64::MAX), u64::MAX);
    }
}
