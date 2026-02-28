"""
tests/test_inference.mojo — End-to-end inference smoke test

Validates the full Mojo port pipeline on a real GGUF model:
  1. Load model weights via llama_model_load_from_file
  2. Create an inference context
  3. Tokenize a short prompt
  4. Run llama_decode (prefill)
  5. Check that logits have the expected shape [n_tokens, vocab_size]
  6. Sample one token and verify it is within [0, vocab_size)

Requires the Qwen2.5-0.5B model downloaded by the test harness:
    models/Qwen_Qwen2.5-0.5B-Instruct-GGUF_qwen2.5-0.5b-instruct-q4_k_m.gguf

Skip gracefully if model is not present.

Run with:
    pixi run mojo test tests/test_inference.mojo
"""

import os
from testing import assert_true, assert_equal

from include.llama import (
    llama_backend_init,
    llama_backend_free,
    llama_model_default_params,
    llama_model_load_from_file,
    llama_context_default_params,
    llama_init_from_model,
    llama_n_vocab,
    llama_tokenize,
    llama_batch_get_one,
    llama_decode,
    llama_get_logits_ith,
    llama_sampler_chain_default_params,
    llama_sampler_chain_init,
    llama_sampler_chain_add,
    llama_sampler_sample,
    llama_sampler_init_greedy,
    llama_token_is_eog,
)
from python import Python

alias MODEL_PATH = "../models/Qwen_Qwen2.5-0.5B-Instruct-GGUF_qwen2.5-0.5b-instruct-q4_k_m.gguf"


fn _model_available() -> Bool:
    """Return True if the test model exists on disk."""
    try:
        var os_mod = Python.import_module("os.path")
        return Bool(os_mod.exists(MODEL_PATH))
    except:
        return False


fn test_model_load() raises:
    """Model loads without error and has a non-empty vocab."""
    if not _model_available():
        print("SKIP test_model_load: model not found at " + MODEL_PATH)
        return
    llama_backend_init()
    var mp = llama_model_default_params()
    var model = llama_model_load_from_file(MODEL_PATH, mp)
    assert_true(llama_n_vocab(model) > 0, "vocab should be non-empty")
    llama_backend_free()


fn test_context_init() raises:
    """Context initialises with the requested n_ctx."""
    if not _model_available():
        print("SKIP test_context_init: model not found")
        return
    llama_backend_init()
    var mp = llama_model_default_params()
    var model = llama_model_load_from_file(MODEL_PATH, mp)
    var cp = llama_context_default_params()
    cp.n_ctx = UInt32(128)
    var ctx = llama_init_from_model(model^, cp)
    assert_equal(ctx.cparams.n_ctx, UInt32(128), "n_ctx should be 128")
    llama_backend_free()


fn test_decode_returns_zero() raises:
    """llama_decode returns 0 (success) for a short prompt."""
    if not _model_available():
        print("SKIP test_decode_returns_zero: model not found")
        return
    llama_backend_init()
    var mp = llama_model_default_params()
    var model = llama_model_load_from_file(MODEL_PATH, mp)
    var cp = llama_context_default_params()
    cp.n_ctx = UInt32(128)
    var ctx = llama_init_from_model(model^, cp)

    var tokens = llama_tokenize(ctx.model, "Hello", add_special=False, parse_special=False)
    assert_true(len(tokens) > 0, "should have at least one token")

    var batch = llama_batch_get_one(tokens)
    var ret = llama_decode(ctx, batch)
    assert_equal(ret, Int32(0), "llama_decode should return 0")
    llama_backend_free()


fn test_logits_shape() raises:
    """After decode, logits have shape [vocab_size]."""
    if not _model_available():
        print("SKIP test_logits_shape: model not found")
        return
    llama_backend_init()
    var mp = llama_model_default_params()
    var model = llama_model_load_from_file(MODEL_PATH, mp)
    var vocab_size = llama_n_vocab(model)
    var cp = llama_context_default_params()
    cp.n_ctx = UInt32(128)
    var ctx = llama_init_from_model(model^, cp)

    var tokens = llama_tokenize(ctx.model, "The", add_special=False, parse_special=False)
    var batch = llama_batch_get_one(tokens)
    _ = llama_decode(ctx, batch)

    var np = Python.import_module("numpy")
    var logits = llama_get_logits_ith(ctx, Int32(-1))
    var shape = logits.shape
    # Last dimension must be vocab_size
    var last_dim = Int(shape[-1])
    assert_equal(last_dim, Int(vocab_size), "last logit dim should equal vocab_size")
    llama_backend_free()


fn test_greedy_sample_in_range() raises:
    """Greedy sampled token ID is within [0, vocab_size)."""
    if not _model_available():
        print("SKIP test_greedy_sample_in_range: model not found")
        return
    llama_backend_init()
    var mp = llama_model_default_params()
    var model = llama_model_load_from_file(MODEL_PATH, mp)
    var vocab_size = Int(llama_n_vocab(model))
    var cp = llama_context_default_params()
    cp.n_ctx = UInt32(128)
    var ctx = llama_init_from_model(model^, cp)

    var tokens = llama_tokenize(ctx.model, "Once", add_special=False, parse_special=False)
    var batch = llama_batch_get_one(tokens)
    _ = llama_decode(ctx, batch)

    var sparams = llama_sampler_chain_default_params()
    var smpl = llama_sampler_chain_init(sparams)
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy())

    var logits = llama_get_logits_ith(ctx, Int32(-1))
    from src.llama-sampler import llama_sampler_sample as _sample
    var tok = _sample(smpl, logits)

    assert_true(tok >= Int32(0), "token should be non-negative")
    assert_true(Int(tok) < vocab_size, "token out of range: " + str(tok))
    llama_backend_free()


def main() raises:
    test_model_load()
    test_context_init()
    test_decode_returns_zero()
    test_logits_shape()
    test_greedy_sample_in_range()
    print("test_inference: all tests passed (or skipped)")
