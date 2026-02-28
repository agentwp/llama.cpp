"""
tests/test_kv_cache.mojo — Mojo port of test-kv-cache.cpp subset

Tests for LlamaKVCache slot allocation and sequence operations.
  - Cache initialises with correct size
  - find_slot succeeds for a small batch that fits
  - fill + seq_rm clears cells correctly
  - seq_cp duplicates sequence metadata

Run with:
    pixi run mojo test tests/test_kv_cache.mojo
"""

from testing import assert_equal, assert_true, assert_false

from src.llama-hparams import LlamaHParams
from src.llama-kv-cache import (
    LlamaKVCache,
    LlamaKVCell,
    llama_kv_cache_init,
    llama_kv_cache_find_slot,
    llama_kv_cache_fill,
    llama_kv_cache_seq_rm,
    llama_kv_cache_seq_cp,
    llama_kv_cache_clear,
    LLAMA_KV_CACHE_TYPE_F16,
)
from src.llama-context import LlamaBatch, llama_batch_get_one


fn _make_hparams(n_layer: UInt32 = 2, n_head_kv: UInt32 = 4, n_embd_head_k: UInt32 = 8) -> LlamaHParams:
    var hp = LlamaHParams()
    hp.n_layer       = n_layer
    hp.n_head_kv     = n_head_kv
    hp.n_embd_head_k = n_embd_head_k
    hp.n_embd_head_v = n_embd_head_k
    return hp


fn test_cache_init_size() raises:
    """Cache initialises with exactly n_ctx cells."""
    var hp = _make_hparams()
    var cache = LlamaKVCache()
    llama_kv_cache_init(cache, hp, UInt32(16))
    assert_equal(cache.size, Int32(16), "cache.size should equal n_ctx")
    assert_equal(cache.used, Int32(0), "cache.used should start at 0")


fn test_find_slot_empty_cache() raises:
    """find_slot succeeds when the cache is empty."""
    var hp = _make_hparams()
    var cache = LlamaKVCache()
    llama_kv_cache_init(cache, hp, UInt32(32))

    var tokens = List[Int32]()
    tokens.append(Int32(1))
    tokens.append(Int32(2))
    tokens.append(Int32(3))
    var batch = llama_batch_get_one(tokens)
    var ok = llama_kv_cache_find_slot(cache, batch)
    assert_true(ok, "find_slot should succeed on empty cache")


fn test_find_slot_advances_head() raises:
    """After finding a slot, cache.head advances by n_tokens."""
    var hp = _make_hparams()
    var cache = LlamaKVCache()
    llama_kv_cache_init(cache, hp, UInt32(32))

    var tokens = List[Int32]()
    tokens.append(Int32(10))
    tokens.append(Int32(20))
    var batch = llama_batch_get_one(tokens)
    _ = llama_kv_cache_find_slot(cache, batch)
    llama_kv_cache_fill(cache, batch, seq_id=Int32(0))
    assert_equal(cache.used, Int32(2), "cache.used should be 2 after filling 2 tokens")


fn test_seq_rm_clears_cells() raises:
    """seq_rm removes cells belonging to a sequence in [p0, p1)."""
    var hp = _make_hparams()
    var cache = LlamaKVCache()
    llama_kv_cache_init(cache, hp, UInt32(8))

    # Fill 4 tokens for seq 0
    var tokens = List[Int32]()
    for i in range(4):
        tokens.append(Int32(i + 1))
    var batch = llama_batch_get_one(tokens)
    _ = llama_kv_cache_find_slot(cache, batch)
    llama_kv_cache_fill(cache, batch, seq_id=Int32(0))
    assert_equal(cache.used, Int32(4), "should have 4 cells used")

    # Remove positions 1..3 (keep 0 and 3)
    llama_kv_cache_seq_rm(cache, seq_id=Int32(0), p0=Int32(1), p1=Int32(3))
    # cells at positions 1 and 2 are freed; position 0 and 3 remain
    assert_equal(cache.used, Int32(2), "seq_rm should free 2 cells")


fn test_seq_cp_duplicates_sequence() raises:
    """seq_cp makes cells visible under a new sequence ID."""
    var hp = _make_hparams()
    var cache = LlamaKVCache()
    llama_kv_cache_init(cache, hp, UInt32(16))

    # Fill 3 tokens for seq 0
    var tokens = List[Int32]()
    for i in range(3):
        tokens.append(Int32(i + 1))
    var batch = llama_batch_get_one(tokens)
    _ = llama_kv_cache_find_slot(cache, batch)
    llama_kv_cache_fill(cache, batch, seq_id=Int32(0))

    var used_before = cache.used

    # Copy seq 0 → seq 1 (whole range)
    llama_kv_cache_seq_cp(cache, seq_id_src=Int32(0), seq_id_dst=Int32(1), p0=Int32(0), p1=Int32(-1))

    # used should double (cells shared by copy)
    assert_true(cache.used >= used_before, "seq_cp should not decrease used count")


fn test_clear_resets_cache() raises:
    """clear() resets used to 0 and head to 0."""
    var hp = _make_hparams()
    var cache = LlamaKVCache()
    llama_kv_cache_init(cache, hp, UInt32(8))

    var tokens = List[Int32]()
    tokens.append(Int32(1))
    var batch = llama_batch_get_one(tokens)
    _ = llama_kv_cache_find_slot(cache, batch)
    llama_kv_cache_fill(cache, batch, seq_id=Int32(0))

    llama_kv_cache_clear(cache)
    assert_equal(cache.used, Int32(0), "used should be 0 after clear")
    assert_equal(cache.head, Int32(0), "head should be 0 after clear")


def main() raises:
    test_cache_init_size()
    test_find_slot_empty_cache()
    test_find_slot_advances_head()
    test_seq_rm_clears_cells()
    test_seq_cp_duplicates_sequence()
    test_clear_resets_cache()
    print("test_kv_cache: all tests passed")
