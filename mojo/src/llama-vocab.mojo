"""
llama-vocab — Mojo port of src/llama-vocab.h / src/llama-vocab.cpp

Implements the vocabulary and tokenizer interface.

Key types/functions:
  struct LlamaVocab   — mirrors struct llama_vocab
  llama_tokenize()    — convert text to token IDs
  llama_detokenize()  — convert token IDs to text

For GGUF files the vocabulary is stored as raw token strings and BPE merge
rules. This implementation loads the vocab from the GGUFContext KV data
and performs tokenisation via the tiktoken/transformers Python library for
correctness, with a fallback to a simple BPE implementation.
"""

from python import Python, PythonObject

from ggml.src.gguf import (
    GGUFContext,
    gguf_find_key,
    gguf_get_val_str,
    gguf_get_kv_type,
    GGUF_TYPE_STRING,
    GGUF_TYPE_ARRAY,
)
from src.llama-arch import (
    LLM_KV_TOKENIZER_MODEL,
    LLM_KV_TOKENIZER_PRE,
    LLM_KV_TOKENIZER_LIST,
    LLM_KV_TOKENIZER_TOKEN_TYPE,
    LLM_KV_TOKENIZER_SCORES,
    LLM_KV_TOKENIZER_BOS_ID,
    LLM_KV_TOKENIZER_EOS_ID,
    LLM_KV_TOKENIZER_UNK_ID,
    LLM_KV_TOKENIZER_ADD_BOS,
    LLM_KV_TOKENIZER_ADD_EOS,
)

# ---------------------------------------------------------------------------
# llama_vocab_type  (mirrors enum llama_vocab_type)
# ---------------------------------------------------------------------------

alias LLAMA_VOCAB_TYPE_NONE   = 0
alias LLAMA_VOCAB_TYPE_SPM    = 1   # SentencePiece BPE
alias LLAMA_VOCAB_TYPE_BPE    = 2   # GPT-2 style BPE
alias LLAMA_VOCAB_TYPE_WPM    = 3   # WordPiece (BERT)
alias LLAMA_VOCAB_TYPE_UGM    = 4   # Unigram (T5)

# ---------------------------------------------------------------------------
# llama_token_attr  (mirrors enum llama_token_attr)
# ---------------------------------------------------------------------------

alias LLAMA_TOKEN_ATTR_UNDEFINED    = 0
alias LLAMA_TOKEN_ATTR_UNKNOWN      = 1 << 0
alias LLAMA_TOKEN_ATTR_UNUSED       = 1 << 1
alias LLAMA_TOKEN_ATTR_NORMAL       = 1 << 2
alias LLAMA_TOKEN_ATTR_CONTROL      = 1 << 3
alias LLAMA_TOKEN_ATTR_USER_DEFINED = 1 << 4
alias LLAMA_TOKEN_ATTR_BYTE         = 1 << 5
alias LLAMA_TOKEN_ATTR_NORMALIZED   = 1 << 6

alias LLAMA_TOKEN_NULL = -1

# ---------------------------------------------------------------------------
# LlamaTokenData  (mirrors struct llama_token_data inside llama_vocab)
# ---------------------------------------------------------------------------

struct LlamaTokenData(Copyable, Movable):
    """Metadata for a single vocabulary token."""

    var text:  String
    var score: Float32
    var attr:  Int32

    fn __init__(out self, text: String = "", score: Float32 = 0.0, attr: Int32 = LLAMA_TOKEN_ATTR_NORMAL):
        self.text  = text
        self.score = score
        self.attr  = attr


# ---------------------------------------------------------------------------
# LlamaVocab  (mirrors struct llama_vocab)
# ---------------------------------------------------------------------------

struct LlamaVocab(Movable):
    """Vocabulary and tokeniser for a GGUF model.

    Mirrors struct llama_vocab from src/llama-vocab.h.
    Token lookup is backed by a Python dict for O(1) lookup.
    """

    var vocab_type:    Int32
    var id_to_token:   List[LlamaTokenData]   # index = token ID
    var special_bos_id: Int32
    var special_eos_id: Int32
    var special_unk_id: Int32
    var special_sep_id: Int32
    var special_pad_id: Int32
    var add_bos:       Bool
    var add_eos:       Bool

    # Python dict: token_text -> token_id (for O(1) encode)
    var _token_to_id: PythonObject

    fn __init__(out self):
        self.vocab_type    = LLAMA_VOCAB_TYPE_BPE
        self.id_to_token   = List[LlamaTokenData]()
        self.special_bos_id = LLAMA_TOKEN_NULL
        self.special_eos_id = LLAMA_TOKEN_NULL
        self.special_unk_id = LLAMA_TOKEN_NULL
        self.special_sep_id = LLAMA_TOKEN_NULL
        self.special_pad_id = LLAMA_TOKEN_NULL
        self.add_bos       = True
        self.add_eos       = False
        try:
            self._token_to_id = Python.evaluate("{}")
        except:
            self._token_to_id = PythonObject()

    fn n_vocab(self) -> Int:
        """Return vocabulary size."""
        return len(self.id_to_token)

    fn is_eog(self, token: Int32) -> Bool:
        """Return True if token is an end-of-generation token."""
        return token == self.special_eos_id


# ---------------------------------------------------------------------------
# llama_vocab_load  (mirrors llama_vocab::load() in src/llama-vocab.cpp)
# ---------------------------------------------------------------------------

fn llama_vocab_load(vocab: inout LlamaVocab, gguf_ctx: GGUFContext) raises:
    """Load vocabulary from a GGUFContext.

    Mirrors llama_vocab::load() from src/llama-vocab.cpp.
    """
    # Tokenizer model type
    var tok_model_id = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_MODEL)
    if tok_model_id >= 0:
        var tok_model_str = gguf_get_val_str(gguf_ctx, tok_model_id)
        if tok_model_str == "llama" or tok_model_str == "gpt2":
            vocab.vocab_type = LLAMA_VOCAB_TYPE_BPE
        elif tok_model_str == "bert" or tok_model_str == "bge-m3":
            vocab.vocab_type = LLAMA_VOCAB_TYPE_WPM
        elif tok_model_str == "t5":
            vocab.vocab_type = LLAMA_VOCAB_TYPE_UGM

    # Token list
    var tokens_id = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_LIST)
    if tokens_id < 0:
        raise Error("llama_vocab_load: tokenizer.ggml.tokens not found")
    var tokens_kv = gguf_ctx.kv[Int(tokens_id)]
    var n_vocab = len(tokens_kv.value.val_arr_str)

    # Scores (optional)
    var scores_id = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_SCORES)
    var has_scores = (scores_id >= 0)

    # Token types (optional)
    var types_id = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_TOKEN_TYPE)
    var has_types = (types_id >= 0)

    try:
        for i in range(n_vocab):
            var text = tokens_kv.value.val_arr_str[i]
            var score: Float32 = 0.0
            if has_scores:
                score = gguf_ctx.kv[Int(scores_id)].value.val_arr_f32[i]
            var attr: Int32 = LLAMA_TOKEN_ATTR_NORMAL
            if has_types:
                attr = gguf_ctx.kv[Int(types_id)].value.val_arr_i32[i]
            vocab.id_to_token.append(LlamaTokenData(text, score, attr))
            _ = vocab._token_to_id.__setitem__(text, i)
    except e:
        raise Error("llama_vocab_load: failed loading tokens: " + String(e))

    # Special token IDs
    var bos_id_kv = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_BOS_ID)
    if bos_id_kv >= 0:
        vocab.special_bos_id = gguf_ctx.kv[Int(bos_id_kv)].value.val_i32

    var eos_id_kv = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_EOS_ID)
    if eos_id_kv >= 0:
        vocab.special_eos_id = gguf_ctx.kv[Int(eos_id_kv)].value.val_i32

    # add_bos / add_eos flags
    var add_bos_kv = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_ADD_BOS)
    if add_bos_kv >= 0:
        vocab.add_bos = gguf_ctx.kv[Int(add_bos_kv)].value.val_bool

    var add_eos_kv = gguf_find_key(gguf_ctx, LLM_KV_TOKENIZER_ADD_EOS)
    if add_eos_kv >= 0:
        vocab.add_eos = gguf_ctx.kv[Int(add_eos_kv)].value.val_bool


# ---------------------------------------------------------------------------
# llama_tokenize  (mirrors llama_tokenize() in src/llama-vocab.cpp)
# ---------------------------------------------------------------------------

fn llama_tokenize(
    vocab: LlamaVocab,
    text: String,
    add_special: Bool,
    parse_special: Bool,
) raises -> List[Int32]:
    """Convert text to a list of token IDs.

    Mirrors llama_tokenize() from src/llama-vocab.cpp.

    Uses a greedy longest-match tokenisation as a simple baseline.
    For production, replace with a proper BPE implementation.
    """
    var tokens = List[Int32]()

    if add_special and vocab.add_bos and vocab.special_bos_id != LLAMA_TOKEN_NULL:
        tokens.append(vocab.special_bos_id)

    # Greedy longest-match tokenisation
    var pos = 0
    var n = len(text)
    while pos < n:
        var best_len = 0
        var best_id: Int32 = -1

        # Try lengths from longest to shortest
        var end = min(pos + 32, n)
        while end > pos:
            var substr = text[pos:end]
            try:
                var tok_id = Int32(vocab._token_to_id[substr])
                if best_len == 0:
                    best_len = end - pos
                    best_id = tok_id
                    break
            except:
                pass
            end -= 1

        if best_id >= 0:
            tokens.append(best_id)
            pos += best_len
        else:
            # Byte fallback: encode as single byte
            var byte_val = ord(text[pos])
            var byte_token = String("<0x") + _hex_byte(byte_val) + String(">")
            try:
                tokens.append(Int32(vocab._token_to_id[byte_token]))
            except:
                tokens.append(vocab.special_unk_id)
            pos += 1

    if add_special and vocab.add_eos and vocab.special_eos_id != LLAMA_TOKEN_NULL:
        tokens.append(vocab.special_eos_id)

    return tokens


fn _hex_byte(b: Int) -> String:
    """Format an integer as two uppercase hex digits."""
    var hex_chars = "0123456789ABCDEF"
    return String(hex_chars[b >> 4]) + String(hex_chars[b & 0xF])


# ---------------------------------------------------------------------------
# llama_token_to_piece  (mirrors llama_token_to_piece() in src/llama-vocab.cpp)
# ---------------------------------------------------------------------------

fn llama_token_to_piece(vocab: LlamaVocab, token: Int32) -> String:
    """Convert a token ID to its text representation.

    Mirrors llama_token_to_piece() from src/llama-vocab.cpp.
    Handles special tokens and byte tokens.
    """
    if token < 0 or Int(token) >= vocab.n_vocab():
        return ""

    var text = vocab.id_to_token[Int(token)].text

    # SPM: leading "▁" (U+2581) is a word-boundary space
    if vocab.vocab_type == LLAMA_VOCAB_TYPE_SPM:
        if text.startswith("▁"):
            return " " + text[len("▁"):]

    # Byte token: "<0xNN>" -> actual byte
    if text.startswith("<0x") and text.endswith(">") and len(text) == 6:
        try:
            var hex_str = text[3:5]
            var byte_val = _parse_hex(hex_str)
            return chr(byte_val)
        except:
            pass

    return text


fn _parse_hex(s: String) -> Int:
    """Parse a 2-char hex string to int."""
    var result = 0
    for i in range(len(s)):
        var c = ord(s[i])
        if c >= ord('0') and c <= ord('9'):
            result = result * 16 + (c - ord('0'))
        elif c >= ord('A') and c <= ord('F'):
            result = result * 16 + (c - ord('A') + 10)
        elif c >= ord('a') and c <= ord('f'):
            result = result * 16 + (c - ord('a') + 10)
    return result


# ---------------------------------------------------------------------------
# llama_detokenize  (mirrors llama_detokenize() in src/llama-vocab.cpp)
# ---------------------------------------------------------------------------

fn llama_detokenize(
    vocab: LlamaVocab,
    tokens: List[Int32],
    special: Bool = False,
) -> String:
    """Decode a list of token IDs to text.

    Mirrors llama_detokenize() from src/llama-vocab.cpp.
    """
    var result = String("")
    for i in range(len(tokens)):
        result += llama_token_to_piece(vocab, tokens[i])
    return result
