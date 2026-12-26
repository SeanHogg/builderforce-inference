# A sequence state by layer kind allocates less; it does not use less RAM (2026-12-25)

A hybrid model (qwen35) has full-attention layers, which need a K/V cache, and recurrent ones, which need a small memory
instead. Every layer used to get both. Now each gets what it uses.

The figures below are bytes **allocated**, that is, address space asked for. They are not RAM saved: the caches come zeroed from
the system, and a page nobody writes takes no memory. The resident figures did not change.

Run 51766917648: Qwen3.5-0.8B-Q8_0, 24 layers of which 18 are recurrent, F32 K/V, ubuntu-24.04. Before and after gave the
same logits hash.

| Sequence state | Before | After | Change |
|---|---|---|---|
| Allocated, context of 4,096 tokens | 429,146,112 bytes | 120,864,768 bytes | −71.8% |
| Allocated, context of 32,768 tokens | 3,247,718,400 bytes | 825,507,840 bytes | −74.6% |
| Resident, whole process on Linux after 512 tokens | 1,730.8 MB | 1,730.6 MB | none |

- Only families with recurrent layers gain. A model whose layers are all full attention (qwen3, llama) allocates what it did.
- It matters where an allocation counts before it is written: a system that does not overcommit, and wasm32's 4 GiB of
  linear memory.
- A sequence state the system refuses the memory for is now an error that names the size. For a cached prefix it is a miss,
  and a copy into the prefix cache is not kept; the result names either. The forward pass's own buffers, the logits and
  the copies of token lists still end the process when they are refused.
  With overcommit Linux can grant the allocation and end the process later, when the pages are written; no error can
  come from that.
