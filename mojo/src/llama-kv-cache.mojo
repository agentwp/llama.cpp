"""
llama-kv-cache — Mojo port of src/llama-kv-cache.h / src/llama-kv-cache.cpp

Implements the key-value cache for autoregressive decoding.

The KV cache is organised as a flat pool of "cells", each holding:
  - The token position (pos)
  - The sequence ID (seq_id)
  - Whether its value has been shifted (SWA / positional shifting)

K and V tensors are stored per-layer as numpy arrays:
  k_l[il]: [n_ctx, n_kv_heads, head_dim] float32
  v_l[il]: [n_ctx, n_kv_heads, head_dim] float32

Mirrors src/llama-kv-cache.h / src/llama-kv-cache.cpp.
"""

from python import Python, PythonObject

from src.llama-hparams import LlamaHParams

alias LLAMA_KV_CACHE_TYPE_F32 = 0
alias LLAMA_KV_CACHE_TYPE_F16 = 1

alias LLAMA_SEQ_ID_NONE = -1
alias LLAMA_POS_NONE    = -1

# ---------------------------------------------------------------------------
# LlamaKVCell  (mirrors struct llama_kv_cell)
# ---------------------------------------------------------------------------

struct LlamaKVCell(Copyable, Movable):
    """One slot in the KV cache pool.

    Mirrors struct llama_kv_cell.
    """

    var pos:       Int32   # token position (-1 = unused)
    var seq_id:    Int32   # sequence ID (-1 = unassigned)
    var has_shift: Bool    # has this cell been position-shifted?

    fn __init__(out self):
        self.pos       = -1
        self.seq_id    = LLAMA_SEQ_ID_NONE
        self.has_shift = False

    fn is_empty(self) -> Bool:
        return self.pos < 0


# ---------------------------------------------------------------------------
# LlamaKVCache  (mirrors class llama_kv_cache)
# ---------------------------------------------------------------------------

struct LlamaKVCache(Movable):
    """KV cache for a single model context.

    Mirrors class llama_kv_cache from src/llama-kv-cache.h.

    K/V arrays are numpy float32 arrays shaped [n_ctx, n_kv_heads, head_dim].
    One pair per layer.
    """

    var cells:   List[LlamaKVCell]   # [n_ctx] pool of cache cells
    var k_l:     List[PythonObject]  # per-layer K arrays
    var v_l:     List[PythonObject]  # per-layer V arrays
    var head:    Int32               # next free slot hint
    var size:    Int32               # total capacity
    var used:    Int32               # number of filled cells
    var kv_type: Int32               # LLAMA_KV_CACHE_TYPE_*

    fn __init__(out self):
        self.cells   = List[LlamaKVCell]()
        self.k_l     = List[PythonObject]()
        self.v_l     = List[PythonObject]()
        self.head    = 0
        self.size    = 0
        self.used    = 0
        self.kv_type = LLAMA_KV_CACHE_TYPE_F16


# ---------------------------------------------------------------------------
# llama_kv_cache_init  (mirrors llama_kv_cache init logic)
# ---------------------------------------------------------------------------

fn llama_kv_cache_init(
    cache: inout LlamaKVCache,
    hparams: LlamaHParams,
    n_ctx: Int32,
    kv_type: Int32 = LLAMA_KV_CACHE_TYPE_F16,
) raises:
    """Allocate KV cache arrays for all layers.

    Mirrors the KV cache initialisation in llama_init_from_model().
    """
    cache.size    = n_ctx
    cache.head    = 0
    cache.used    = 0
    cache.kv_type = kv_type

    var np = Python.import_module("numpy")
    var np_dtype = if kv_type == LLAMA_KV_CACHE_TYPE_F32 { np.float32 } else { np.float16 }

    var n_kv_heads = Int(hparams.n_head_kv)
    var head_dim   = Int(hparams.n_embd_head_k)
    var n_layers   = Int(hparams.n_layer)
    var ctx        = Int(n_ctx)

    for _ in range(len(cache.cells)):
        pass
    cache.cells = List[LlamaKVCell]()
    for _ in range(ctx):
        cache.cells.append(LlamaKVCell())

    cache.k_l = List[PythonObject]()
    cache.v_l = List[PythonObject]()
    for _ in range(n_layers):
        cache.k_l.append(np.zeros([ctx, n_kv_heads, head_dim], dtype=np_dtype))
        cache.v_l.append(np.zeros([ctx, n_kv_heads, head_dim], dtype=np_dtype))


# ---------------------------------------------------------------------------
# llama_kv_cache_find_slot  (mirrors llama_kv_cache::find_slot())
# ---------------------------------------------------------------------------

fn llama_kv_cache_find_slot(
    cache: inout LlamaKVCache,
    n_tokens: Int32,
) -> Int32:
    """Find a contiguous run of n_tokens free cells.

    Returns the start slot index, or -1 if no room.
    Mirrors llama_kv_cache::find_slot() from src/llama-kv-cache.cpp.
    """
    var n = Int(cache.size)
    var needed = Int(n_tokens)

    # Linear scan from head for a contiguous block
    for start in range(n):
        var fits = True
        for j in range(needed):
            if (start + j) >= n or not cache.cells[start + j].is_empty():
                fits = False
                break
        if fits:
            cache.head = Int32(start)
            return Int32(start)

    return -1


# ---------------------------------------------------------------------------
# llama_kv_cache_fill  — fill cells for a batch
# ---------------------------------------------------------------------------

fn llama_kv_cache_fill(
    cache: inout LlamaKVCache,
    slot: Int32,
    seq_id: Int32,
    positions: List[Int32],
) raises:
    """Mark cells as occupied after prefill.

    Mirrors the cell-filling logic in llama_kv_cache::apply_ubatch().
    """
    for i in range(len(positions)):
        var cidx = Int(slot) + i
        if cidx >= Int(cache.size):
            raise Error("llama_kv_cache_fill: out of bounds")
        cache.cells[cidx].pos    = positions[i]
        cache.cells[cidx].seq_id = seq_id
        cache.used += 1


# ---------------------------------------------------------------------------
# llama_kv_cache_seq_rm  (mirrors llama_kv_cache::seq_rm())
# ---------------------------------------------------------------------------

fn llama_kv_cache_seq_rm(
    cache: inout LlamaKVCache,
    seq_id: Int32,
    p0: Int32,
    p1: Int32,
) raises:
    """Remove KV cells belonging to seq_id with positions in [p0, p1).

    Mirrors llama_kv_cache_seq_rm() from src/llama-kv-cache.cpp.
    p0 = -1 means start from beginning; p1 = -1 means remove to end.
    """
    for i in range(Int(cache.size)):
        var cell = cache.cells[i]
        if cell.seq_id != seq_id:
            continue
        var in_range = True
        if p0 >= 0 and cell.pos < p0:
            in_range = False
        if p1 >= 0 and cell.pos >= p1:
            in_range = False
        if in_range:
            cache.cells[i].pos    = -1
            cache.cells[i].seq_id = LLAMA_SEQ_ID_NONE
            cache.used -= 1


# ---------------------------------------------------------------------------
# llama_kv_cache_seq_cp  (mirrors llama_kv_cache::seq_cp())
# ---------------------------------------------------------------------------

fn llama_kv_cache_seq_cp(
    cache: inout LlamaKVCache,
    seq_id_src: Int32,
    seq_id_dst: Int32,
    p0: Int32,
    p1: Int32,
) raises:
    """Copy KV entries from one sequence to another.

    Mirrors llama_kv_cache_seq_cp() from src/llama-kv-cache.cpp.
    """
    var src_cells = List[Int]()
    for i in range(Int(cache.size)):
        var cell = cache.cells[i]
        if cell.seq_id != seq_id_src:
            continue
        var in_range = True
        if p0 >= 0 and cell.pos < p0:
            in_range = False
        if p1 >= 0 and cell.pos >= p1:
            in_range = False
        if in_range:
            src_cells.append(i)

    var np = Python.import_module("numpy")
    for _, src_i in enumerate(src_cells):
        # Find a free destination slot
        var dst_i = -1
        for j in range(Int(cache.size)):
            if cache.cells[j].is_empty():
                dst_i = j
                break
        if dst_i < 0:
            raise Error("llama_kv_cache_seq_cp: no free slots for copy")

        cache.cells[dst_i].pos    = cache.cells[src_i].pos
        cache.cells[dst_i].seq_id = seq_id_dst
        cache.used += 1

        # Copy K/V arrays for all layers
        for il in range(len(cache.k_l)):
            cache.k_l[il][dst_i] = cache.k_l[il][src_i]
            cache.v_l[il][dst_i] = cache.v_l[il][src_i]


# ---------------------------------------------------------------------------
# llama_kv_cache_clear  (mirrors llama_kv_cache_clear())
# ---------------------------------------------------------------------------

fn llama_kv_cache_clear(cache: inout LlamaKVCache) raises:
    """Clear all KV cache entries.

    Mirrors llama_kv_cache_clear() from src/llama-kv-cache.cpp.
    """
    var np = Python.import_module("numpy")
    for i in range(Int(cache.size)):
        cache.cells[i].pos    = -1
        cache.cells[i].seq_id = LLAMA_SEQ_ID_NONE
    cache.used = 0
    cache.head = 0
    for il in range(len(cache.k_l)):
        _ = cache.k_l[il].__imul__(0)
        _ = cache.v_l[il].__imul__(0)
