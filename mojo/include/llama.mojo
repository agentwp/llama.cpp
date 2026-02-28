"""
include/llama.mojo — Mojo port of include/llama.h

The public-facing llama.cpp API. Mirrors include/llama.h exactly:
  - Model loading and lifecycle
  - Context creation and management
  - Tokenization
  - Decoding (inference)
  - Logit access
  - Sampling chain

All names match the C API exactly so call sites are a direct translation.
"""

from python import Python, PythonObject

from src.llama-hparams import LlamaHParams
from src.llama-vocab import LlamaVocab, llama_tokenize as _llama_tokenize, llama_token_to_piece as _llama_token_to_piece, llama_detokenize as _llama_detokenize
from src.llama-model import LlamaModel
from src.llama-model-loader import LlamaModelParams, llama_model_load_from_file as _llama_model_load_from_file, llama_model_default_params as _llama_model_default_params
from src.llama-context import LlamaContext, LlamaContextParams, LlamaBatch, llama_context_default_params as _llama_context_default_params, llama_init_from_model as _llama_init_from_model, llama_decode as _llama_decode, llama_get_logits as _llama_get_logits, llama_get_logits_ith as _llama_get_logits_ith, llama_batch_get_one as _llama_batch_get_one
from src.llama-sampler import LlamaSampler, LlamaSamplerChain, LlamaSamplerChainParams, llama_sampler_chain_default_params as _llama_sampler_chain_default_params, llama_sampler_chain_init as _llama_sampler_chain_init, llama_sampler_chain_add as _llama_sampler_chain_add, llama_sampler_sample as _llama_sampler_sample, llama_sampler_init_greedy as _llama_sampler_init_greedy, llama_sampler_init_top_k as _llama_sampler_init_top_k, llama_sampler_init_top_p as _llama_sampler_init_top_p, llama_sampler_init_temp as _llama_sampler_init_temp, llama_sampler_init_dist as _llama_sampler_init_dist

# ---------------------------------------------------------------------------
# Special token constants  (mirrors include/llama.h)
# ---------------------------------------------------------------------------

alias LLAMA_TOKEN_NULL = -1

alias LLAMA_VOCAB_TYPE_NONE = 0
alias LLAMA_VOCAB_TYPE_SPM  = 1  # SentencePiece
alias LLAMA_VOCAB_TYPE_BPE  = 2  # Byte-Pair Encoding
alias LLAMA_VOCAB_TYPE_WPM  = 3  # WordPiece
alias LLAMA_VOCAB_TYPE_UGM  = 4  # Unigram

alias LLAMA_FTYPE_ALL_F32              = 0
alias LLAMA_FTYPE_MOSTLY_F16           = 1
alias LLAMA_FTYPE_MOSTLY_Q4_0          = 2
alias LLAMA_FTYPE_MOSTLY_Q4_1          = 3
alias LLAMA_FTYPE_MOSTLY_Q8_0          = 7
alias LLAMA_FTYPE_MOSTLY_Q5_0          = 8
alias LLAMA_FTYPE_MOSTLY_Q5_1          = 9
alias LLAMA_FTYPE_MOSTLY_Q2_K          = 10
alias LLAMA_FTYPE_MOSTLY_Q3_K_S        = 11
alias LLAMA_FTYPE_MOSTLY_Q3_K_M        = 12
alias LLAMA_FTYPE_MOSTLY_Q3_K_L        = 13
alias LLAMA_FTYPE_MOSTLY_Q4_K_S        = 14
alias LLAMA_FTYPE_MOSTLY_Q4_K_M        = 15
alias LLAMA_FTYPE_MOSTLY_Q5_K_S        = 16
alias LLAMA_FTYPE_MOSTLY_Q5_K_M        = 17
alias LLAMA_FTYPE_MOSTLY_Q6_K          = 18

# ---------------------------------------------------------------------------
# Backend lifecycle  (mirrors llama_backend_init / llama_backend_free)
# ---------------------------------------------------------------------------

fn llama_backend_init():
    """Initialise the backend. Call once before any other llama function.

    Mirrors llama_backend_init() from include/llama.h.
    In the Mojo port this is a no-op; backends are lazily initialised.
    """
    pass


fn llama_backend_free():
    """Free backend resources. Call once at program exit.

    Mirrors llama_backend_free() from include/llama.h.
    """
    pass


fn llama_numa_init(numa: Int32):
    """NUMA optimisation hint. No-op in the Mojo port.

    Mirrors llama_numa_init() from include/llama.h.
    """
    pass


# ---------------------------------------------------------------------------
# Model params
# ---------------------------------------------------------------------------

fn llama_model_default_params() -> LlamaModelParams:
    """Return default model load parameters.

    Mirrors llama_model_default_params() from include/llama.h.
    """
    return _llama_model_default_params()


# ---------------------------------------------------------------------------
# Model load / free
# ---------------------------------------------------------------------------

fn llama_model_load_from_file(
    path_model: String,
    params: LlamaModelParams,
) raises -> LlamaModel:
    """Load a model from a GGUF file.

    Mirrors llama_model_load_from_file() from include/llama.h.
    """
    return _llama_model_load_from_file(path_model, params)


fn llama_model_free(owned model: LlamaModel):
    """Free model memory. In Mojo the model is value-typed; this is a no-op.

    Mirrors llama_model_free() from include/llama.h.
    """
    pass


# ---------------------------------------------------------------------------
# Context params
# ---------------------------------------------------------------------------

fn llama_context_default_params() -> LlamaContextParams:
    """Return default context parameters.

    Mirrors llama_context_default_params() from include/llama.h.
    """
    return _llama_context_default_params()


# ---------------------------------------------------------------------------
# Context init / free
# ---------------------------------------------------------------------------

fn llama_init_from_model(
    model: LlamaModel,
    params: LlamaContextParams,
) raises -> LlamaContext:
    """Create an inference context bound to model.

    Mirrors llama_init_from_model() from include/llama.h.
    """
    return _llama_init_from_model(model^, params)


fn llama_free(owned ctx: LlamaContext):
    """Free context memory. In Mojo the context is value-typed; no-op.

    Mirrors llama_free() from include/llama.h.
    """
    pass


# ---------------------------------------------------------------------------
# Context getters
# ---------------------------------------------------------------------------

fn llama_n_ctx(ctx: LlamaContext) -> UInt32:
    """Return the context window length.

    Mirrors llama_n_ctx() from include/llama.h.
    """
    return ctx.cparams.n_ctx


fn llama_n_batch(ctx: LlamaContext) -> UInt32:
    """Return the maximum batch size.

    Mirrors llama_n_batch() from include/llama.h.
    """
    return ctx.cparams.n_batch


# ---------------------------------------------------------------------------
# Model getters
# ---------------------------------------------------------------------------

fn llama_n_vocab(model: LlamaModel) -> Int32:
    """Return the vocabulary size.

    Mirrors llama_n_vocab() from include/llama.h.
    """
    return Int32(len(model.vocab.id_to_token))


fn llama_n_ctx_train(model: LlamaModel) -> Int32:
    """Return the training context length.

    Mirrors llama_n_ctx_train() from include/llama.h.
    """
    return Int32(model.hparams.n_ctx_train)


fn llama_n_embd(model: LlamaModel) -> Int32:
    """Return the embedding dimension.

    Mirrors llama_n_embd() from include/llama.h.
    """
    return Int32(model.hparams.n_embd)


fn llama_n_layer(model: LlamaModel) -> Int32:
    """Return the number of transformer layers.

    Mirrors llama_n_layer() from include/llama.h.
    """
    return Int32(model.hparams.n_layer)


fn llama_model_has_encoder(model: LlamaModel) -> Bool:
    """Whether the model has a separate encoder (e.g. T5). Always False for LLaMA.

    Mirrors llama_model_has_encoder() from include/llama.h.
    """
    return False


fn llama_model_has_decoder(model: LlamaModel) -> Bool:
    """Whether the model has a decoder. Always True for causal LMs.

    Mirrors llama_model_has_decoder() from include/llama.h.
    """
    return True


# ---------------------------------------------------------------------------
# Vocabulary / special tokens
# ---------------------------------------------------------------------------

fn llama_token_bos(model: LlamaModel) -> Int32:
    """Return the BOS (beginning-of-sequence) token ID.

    Mirrors llama_token_bos() from include/llama.h.
    """
    return model.vocab.special_bos_id


fn llama_token_eos(model: LlamaModel) -> Int32:
    """Return the EOS (end-of-sequence) token ID.

    Mirrors llama_token_eos() from include/llama.h.
    """
    return model.vocab.special_eos_id


fn llama_token_eot(model: LlamaModel) -> Int32:
    """Return the EOT (end-of-turn) token ID.

    Mirrors llama_token_eot() from include/llama.h.
    """
    return model.vocab.special_eot_id


fn llama_token_pad(model: LlamaModel) -> Int32:
    """Return the padding token ID.

    Mirrors llama_token_pad() from include/llama.h.
    """
    return model.vocab.special_pad_id


fn llama_token_is_eog(model: LlamaModel, token: Int32) -> Bool:
    """Return True if token is an end-of-generation token.

    Mirrors llama_token_is_eog() from include/llama.h.
    """
    return token == model.vocab.special_eos_id or token == model.vocab.special_eot_id


fn llama_token_is_control(model: LlamaModel, token: Int32) -> Bool:
    """Return True if token is a control token.

    Mirrors llama_token_is_control() from include/llama.h.
    """
    if token < 0 or token >= len(model.vocab.id_to_token):
        return False
    return model.vocab.id_to_token[Int(token)].ttype == 3  # LLAMA_TOKEN_TYPE_CONTROL


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

fn llama_tokenize(
    model: LlamaModel,
    text: String,
    add_special: Bool,
    parse_special: Bool,
) raises -> List[Int32]:
    """Tokenize text into token IDs.

    Mirrors llama_tokenize() from include/llama.h.
    Returns a list of token IDs.
    """
    return _llama_tokenize(model.vocab, text, add_special, parse_special)


fn llama_token_to_piece(model: LlamaModel, token: Int32) raises -> String:
    """Convert a single token ID to its string representation.

    Mirrors llama_token_to_piece() from include/llama.h.
    """
    return _llama_token_to_piece(model.vocab, token)


fn llama_detokenize(
    model: LlamaModel,
    tokens: List[Int32],
    remove_special: Bool,
    unparse_special: Bool,
) raises -> String:
    """Convert a list of token IDs back to text.

    Mirrors llama_detokenize() from include/llama.h.
    """
    return _llama_detokenize(model.vocab, tokens, remove_special)


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

fn llama_batch_get_one(tokens: List[Int32]) -> LlamaBatch:
    """Create a single-sequence batch from a list of token IDs.

    Mirrors llama_batch_get_one() from include/llama.h.
    """
    return _llama_batch_get_one(tokens)


fn llama_batch_init(n_tokens_max: Int32, embd: Int32, n_seq_max: Int32) -> LlamaBatch:
    """Allocate an empty batch with capacity for n_tokens_max tokens.

    Mirrors llama_batch_init() from include/llama.h.
    In the Mojo port the batch grows dynamically so this just returns an
    empty LlamaBatch.
    """
    return LlamaBatch()


fn llama_batch_free(owned batch: LlamaBatch):
    """Free batch storage. No-op in the Mojo port (value semantics).

    Mirrors llama_batch_free() from include/llama.h.
    """
    pass


# ---------------------------------------------------------------------------
# Decode / encode
# ---------------------------------------------------------------------------

fn llama_decode(ctx: inout LlamaContext, batch: LlamaBatch) raises -> Int32:
    """Run one forward pass for the tokens in batch.

    Mirrors llama_decode() from include/llama.h.
    Returns 0 on success, -1 on error.
    """
    return _llama_decode(ctx, batch)


# ---------------------------------------------------------------------------
# Logits
# ---------------------------------------------------------------------------

fn llama_get_logits(ctx: LlamaContext) -> PythonObject:
    """Return the full logit buffer (numpy float32 array).

    Mirrors llama_get_logits() from include/llama.h.
    Shape: [n_output_tokens, vocab_size] or [vocab_size].
    """
    return _llama_get_logits(ctx)


fn llama_get_logits_ith(ctx: LlamaContext, i: Int32) -> PythonObject:
    """Return logits for the i-th output token.

    Mirrors llama_get_logits_ith() from include/llama.h.
    Use i = -1 to get the last token's logits.
    """
    return _llama_get_logits_ith(ctx, i)


# ---------------------------------------------------------------------------
# Sampler chain
# ---------------------------------------------------------------------------

fn llama_sampler_chain_default_params() -> LlamaSamplerChainParams:
    """Return default sampler chain parameters.

    Mirrors llama_sampler_chain_default_params() from include/llama.h.
    """
    return _llama_sampler_chain_default_params()


fn llama_sampler_chain_init(
    params: LlamaSamplerChainParams,
) -> LlamaSamplerChain:
    """Create an empty sampler chain.

    Mirrors llama_sampler_chain_init() from include/llama.h.
    """
    return _llama_sampler_chain_init(params)


fn llama_sampler_chain_add(
    chain: inout LlamaSamplerChain,
    smpl: LlamaSampler,
):
    """Append a sampler to the chain (ownership transferred).

    Mirrors llama_sampler_chain_add() from include/llama.h.
    """
    _llama_sampler_chain_add(chain, smpl)


fn llama_sampler_chain_free(owned chain: LlamaSamplerChain):
    """Free sampler chain resources. No-op in Mojo (value semantics).

    Mirrors llama_sampler_chain_free() from include/llama.h.
    """
    pass


fn llama_sampler_init_greedy() -> LlamaSampler:
    """Create a greedy (argmax) sampler.

    Mirrors llama_sampler_init_greedy() from include/llama.h.
    """
    return _llama_sampler_init_greedy()


fn llama_sampler_init_top_k(k: Int32) -> LlamaSampler:
    """Create a top-k sampler.

    Mirrors llama_sampler_init_top_k() from include/llama.h.
    """
    return _llama_sampler_init_top_k(k)


fn llama_sampler_init_top_p(p: Float32, min_keep: Int) -> LlamaSampler:
    """Create a nucleus (top-p) sampler.

    Mirrors llama_sampler_init_top_p() from include/llama.h.
    """
    return _llama_sampler_init_top_p(p, min_keep)


fn llama_sampler_init_temp(temp: Float32) -> LlamaSampler:
    """Create a temperature sampler.

    Mirrors llama_sampler_init_temp() from include/llama.h.
    """
    return _llama_sampler_init_temp(temp)


fn llama_sampler_init_dist(seed: UInt32) -> LlamaSampler:
    """Create a distribution sampler with the given random seed.

    Mirrors llama_sampler_init_dist() from include/llama.h.
    """
    return _llama_sampler_init_dist(Int32(seed))


fn llama_sampler_sample(
    smpl: inout LlamaSamplerChain,
    ctx: LlamaContext,
    idx: Int32,
) raises -> Int32:
    """Sample the next token from the logits at position idx.

    Mirrors llama_sampler_sample() from include/llama.h.
    idx = -1 selects the last computed logit row.
    """
    var logits = llama_get_logits_ith(ctx, idx)
    return _llama_sampler_sample(smpl, logits)
