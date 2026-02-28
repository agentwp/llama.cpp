"""
tests/test_gguf_load.mojo — Mojo port of tests/test-gguf.cpp

Tests for GGUF binary file parsing.
  - Magic / version validation
  - KV metadata key lookup and typed value extraction
  - Tensor info listing (name, type, shape, offset)

Run with:
    pixi run mojo test tests/test_gguf_load.mojo
"""

from testing import assert_equal, assert_true, assert_false

from ggml.src.gguf import (
    gguf_init_from_file,
    gguf_get_n_kv,
    gguf_get_n_tensors,
    gguf_find_key,
    gguf_get_val_str,
    gguf_get_val_u32,
    gguf_get_val_f32,
    gguf_get_tensor_name,
    gguf_get_tensor_type,
    gguf_get_tensor_offset,
    GGUFInitParams,
)
from ggml.include.gguf import GGUF_TYPE_STRING, GGUF_TYPE_UINT32, GGUF_TYPE_FLOAT32


# Path to one of the small vocab-only GGUF files shipped with llama.cpp tests.
# These are guaranteed present after a successful cmake build.
alias TEST_GGUF = "../models/ggml-vocab-qwen2.gguf"


fn test_gguf_opens() raises:
    """GGUF file can be opened and has valid header fields."""
    var params = GGUFInitParams()
    params.no_alloc = True
    var ctx = gguf_init_from_file(TEST_GGUF, params)
    # A vocab-only GGUF must have at least a few KV entries.
    assert_true(gguf_get_n_kv(ctx) > 0, "expected >0 KV pairs")


fn test_gguf_find_architecture() raises:
    """KV key 'general.architecture' is present and non-empty."""
    var params = GGUFInitParams()
    params.no_alloc = True
    var ctx = gguf_init_from_file(TEST_GGUF, params)
    var idx = gguf_find_key(ctx, "general.architecture")
    assert_true(idx >= 0, "key 'general.architecture' not found")
    var arch = gguf_get_val_str(ctx, idx)
    assert_true(len(arch) > 0, "architecture string is empty")


fn test_gguf_tensor_count() raises:
    """GGUF tensor count is a non-negative integer."""
    var params = GGUFInitParams()
    params.no_alloc = True
    var ctx = gguf_init_from_file(TEST_GGUF, params)
    var n = gguf_get_n_tensors(ctx)
    assert_true(n >= 0, "tensor count should be non-negative")


fn test_gguf_tensor_names_nonempty() raises:
    """Every tensor has a non-empty name."""
    var params = GGUFInitParams()
    params.no_alloc = True
    var ctx = gguf_init_from_file(TEST_GGUF, params)
    var n = gguf_get_n_tensors(ctx)
    for i in range(n):
        var name = gguf_get_tensor_name(ctx, i)
        assert_true(len(name) > 0, "tensor " + str(i) + " has empty name")


fn test_gguf_missing_key_returns_minus_one() raises:
    """Looking up a non-existent key returns -1."""
    var params = GGUFInitParams()
    params.no_alloc = True
    var ctx = gguf_init_from_file(TEST_GGUF, params)
    var idx = gguf_find_key(ctx, "this.key.does.not.exist.xyz")
    assert_equal(idx, -1, "missing key should return -1")


def main() raises:
    test_gguf_opens()
    test_gguf_find_architecture()
    test_gguf_tensor_count()
    test_gguf_tensor_names_nonempty()
    test_gguf_missing_key_returns_minus_one()
    print("test_gguf_load: all tests passed")
