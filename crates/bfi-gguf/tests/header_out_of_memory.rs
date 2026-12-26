//! A machine without memory for a header's values: the parse ends in an error. A process of
//! its own, for the allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::ErrorKind;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use bfi_gguf::{writer::write_gguf, GgufError, MetaValue, ModelHeader};

/// The system's allocator without room for `LIMIT` bytes at once.
struct Limited;
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

// SAFETY: a null pointer is a refusal; everything else is the system allocator's own answer.
// `alloc_zeroed` and `realloc` are the trait's, over these two.
unsafe impl GlobalAlloc for Limited {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, passed on.
        if layout.size() < LIMIT.load(Relaxed) { unsafe { System.alloc(layout) } } else { std::ptr::null_mut() }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Limited = Limited;

/// The header in `bytes` where `room` bytes at once are refused.
fn without(room: usize, bytes: &[u8]) -> Result<ModelHeader, GgufError> {
    LIMIT.store(room, Relaxed);
    let parsed = ModelHeader::from_bytes(bytes);
    LIMIT.store(usize::MAX, Relaxed);
    parsed
}

#[test]
fn regression_a_header_there_is_no_memory_for_is_an_error() {
    // regression: a list's room, and a text's, was made with a call that ends the process when
    // it is refused.
    const N: usize = 20_000;
    let list = MetaValue::Array(vec![MetaValue::U8(7); N]);
    let values = [(list, N * size_of::<MetaValue>()), (MetaValue::String("x".repeat(N)), N)];
    for (value, room) in values {
        let bytes = write_gguf(&[("k".to_string(), value.clone())].into(), &[]).unwrap();
        let parsed = without(room, &bytes);
        assert!(matches!(&parsed, Err(GgufError::Io(e)) if e.kind() == ErrorKind::OutOfMemory), "{:?}", parsed.err());
        // With the memory back, the same bytes parse.
        assert_eq!(ModelHeader::from_bytes(&bytes).unwrap().metadata["k"], value);
    }

    // regression: a text of bytes that are none was made by doubling, past the size it got.
    let mut bytes = write_gguf(&[("k".to_string(), MetaValue::String("x".repeat(N)))].into(), &[]).unwrap();
    bytes.iter_mut().filter(|b| **b == b'x').for_each(|b| *b = 0xFF);
    let text = "\u{FFFD}".repeat(N);
    assert_eq!(without(text.len() + 1, &bytes).unwrap().metadata["k"], MetaValue::String(text));
}
