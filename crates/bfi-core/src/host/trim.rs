//! Memory that this process has freed and still has.

/// Give the memory that was freed back to the system, as far as the allocator kept it.
///
/// glibc frees a large block straight to the system only while it takes such blocks from there, one
/// by one. Each one that is freed raises the size from which it does, up to 32 MiB, and what is
/// smaller comes from its heaps after that. A heap gives back its end alone: free blocks between
/// others stay the process's, and other programs cannot have them. This gives back every whole page
/// of them, in all heaps (`malloc_trim(3)`, `mallopt(3)`). Each heap is locked while its turn lasts,
/// so call this when memory is short and not after every block. Elsewhere it does nothing.
pub fn return_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: it takes no pointer, and any thread may call it at any time. Its answer only says
        // whether there was something to give back.
        unsafe { malloc_trim(0) };
    }
}
