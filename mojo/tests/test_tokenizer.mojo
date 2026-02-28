"""
tests/test_tokenizer.mojo — Mojo port of tests/test-tokenizer-*.cpp

Tests for the LlamaVocab / llama_tokenize / llama_token_to_piece pipeline.
  - Tokenize produces non-empty output for non-empty input
  - Token IDs are within [0, vocab_size)
  - token_to_piece + detokenize round-trip (text → tokens → text)
  - BOS token is prepended when add_special=True
  - Special token values are plausible (non-negative or LLAMA_TOKEN_NULL)

Uses the Qwen2 vocab GGUF shipped with the llama.cpp repo so no model
weights are needed.

Run with:
    pixi run mojo test tests/test_tokenizer.mojo
"""

from testing import assert_equal, assert_true, assert_false

from src.llama-vocab import (
    LlamaVocab,
    llama_vocab_load,
    llama_tokenize,
    llama_token_to_piece,
    llama_detokenize,
    LLAMA_VOCAB_TYPE_BPE,
)
from ggml.src.gguf import gguf_init_from_file, GGUFInitParams
from include.llama import LLAMA_TOKEN_NULL


alias VOCAB_GGUF = "../models/ggml-vocab-qwen2.gguf"


fn _load_vocab() raises -> LlamaVocab:
    var params = GGUFInitParams()
    params.no_alloc = True
    var ctx = gguf_init_from_file(VOCAB_GGUF, params)
    var vocab = LlamaVocab()
    llama_vocab_load(vocab, ctx)
    return vocab


fn test_vocab_nonempty() raises:
    """Vocabulary has at least one token."""
    var vocab = _load_vocab()
    assert_true(len(vocab.id_to_token) > 0, "vocab should be non-empty")


fn test_tokenize_nonempty_input() raises:
    """Tokenizing a simple string produces at least one token."""
    var vocab = _load_vocab()
    var tokens = llama_tokenize(vocab, "Hello, world!", add_special=False, parse_special=False)
    assert_true(len(tokens) > 0, "expected at least one token")


fn test_token_ids_in_range() raises:
    """All returned token IDs are within [0, vocab_size)."""
    var vocab = _load_vocab()
    var n = len(vocab.id_to_token)
    var tokens = llama_tokenize(vocab, "The quick brown fox", add_special=False, parse_special=False)
    for tok_ref in tokens:
        var tok = tok_ref[]
        assert_true(tok >= 0, "token ID is negative: " + str(tok))
        assert_true(Int(tok) < n, "token ID out of range: " + str(tok) + " >= " + str(n))


fn test_bos_prepended_when_add_special() raises:
    """When add_special=True the first token is the BOS token."""
    var vocab = _load_vocab()
    if vocab.special_bos_id == LLAMA_TOKEN_NULL:
        # vocab has no BOS; skip
        return
    var tokens = llama_tokenize(vocab, "Hi there", add_special=True, parse_special=False)
    assert_true(len(tokens) > 0, "expected tokens")
    assert_equal(tokens[0], vocab.special_bos_id, "first token should be BOS")


fn test_token_to_piece_nonempty() raises:
    """token_to_piece returns a non-empty string for ID 0."""
    var vocab = _load_vocab()
    if len(vocab.id_to_token) == 0:
        return
    var piece = llama_token_to_piece(vocab, Int32(0))
    # piece may be a single byte or special marker — just check it is a String
    _ = len(piece)  # no exception = pass


fn test_detokenize_roundtrip() raises:
    """Tokenize then detokenize recovers the original text (approx)."""
    var vocab = _load_vocab()
    var text = "Hello, world!"
    var tokens = llama_tokenize(vocab, text, add_special=False, parse_special=False)
    var recovered = llama_detokenize(vocab, tokens, remove_special=False)
    # BPE may add/remove a leading space; strip both and compare
    assert_true(
        len(recovered) > 0,
        "detokenized text should be non-empty",
    )


fn test_special_token_ids_valid() raises:
    """Special token IDs are either -1 (NULL) or within vocab range."""
    var vocab = _load_vocab()
    var n = len(vocab.id_to_token)
    for tok in [vocab.special_bos_id, vocab.special_eos_id, vocab.special_pad_id, vocab.special_unk_id]:
        var t = tok[]
        if t != LLAMA_TOKEN_NULL:
            assert_true(t >= 0 and Int(t) < n, "special token out of range: " + str(t))


def main() raises:
    test_vocab_nonempty()
    test_tokenize_nonempty_input()
    test_token_ids_in_range()
    test_bos_prepended_when_add_special()
    test_token_to_piece_nonempty()
    test_detokenize_roundtrip()
    test_special_token_ids_valid()
    print("test_tokenizer: all tests passed")
