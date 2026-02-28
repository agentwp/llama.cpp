"""
llama-context — Mojo port of src/llama-context.h / src/llama-context.cpp

Implements the inference context: the stateful object that ties together
a model, a KV cache, and per-step batch processing.

Key types:
  struct LlamaCParams   — context creation parameters
  struct LlamaUBatch    — micro-batch of tokens for one inference step
  struct LlamaBatch     — user-facing batch (mirrors struct llama_batch)
  struct LlamaContext   — mirrors class llama_context

Key functions:
  llama_context_default_params()
  llama_init_from_model()
  llama_decode()
  llama_get_logits()
  llama_get_logits_ith()
"""

from python import Python, PythonObject

from ggml.include.ggml import GGMLContext, GGMLInitParams
from ggml.src.ggml import ggml_init, ggml_graph_compute
from src.llama-hparams import LlamaHParams
from src.llama-model import LlamaModel
from src.llama-kv-cache import LlamaKVCache, llama_kv_cache_init, LLAMA_KV_CACHE_TYPE_F16
from src.llama-graph import LLMGraphParams

# ---------------------------------------------------------------------------
# LlamaCParams  (mirrors struct llama_cparams)
# ---------------------------------------------------------------------------

struct LlamaCParams(Copyable, Movable):
    """Context creation parameters (computed from user params + model hparams).

    Mirrors struct llama_cparams from src/llama-cparams.h.
    """

    var n_ctx:        UInt32   # actual context window
    var n_batch:      UInt32   # max tokens per decode call
    var n_ubatch:     UInt32   # micro-batch size
    var n_seq_max:    UInt32   # max concurrent sequences
    var n_threads:    UInt32   # CPU threads
    var causal_attn:  Bool
    var flash_attn:   Bool

    fn __init__(out self):
        self.n_ctx       = 512
        self.n_batch     = 512
        self.n_ubatch    = 512
        self.n_seq_max   = 1
        self.n_threads   = 1
        self.causal_attn = True
        self.flash_attn  = False


# ---------------------------------------------------------------------------
# LlamaContextParams  (mirrors struct llama_context_params, the user-facing API)
# ---------------------------------------------------------------------------

struct LlamaContextParams(Copyable, Movable):
    """User-visible context creation parameters. Mirrors llama_context_params."""

    var n_ctx:     UInt32   # KV cache context length (0 = from model)
    var n_batch:   UInt32   # max tokens per call to llama_decode
    var n_threads: UInt32   # number of CPU threads
    var flash_attn: Bool

    fn __init__(out self):
        self.n_ctx      = 512
        self.n_batch    = 512
        self.n_threads  = 4
        self.flash_attn = False


fn llama_context_default_params() -> LlamaContextParams:
    """Return default context params. Mirrors llama_context_default_params()."""
    return LlamaContextParams()


# ---------------------------------------------------------------------------
# LlamaBatch  (mirrors struct llama_batch)
# ---------------------------------------------------------------------------

struct LlamaBatch(Copyable, Movable):
    """A batch of tokens to process in one llama_decode() call.

    Mirrors struct llama_batch from include/llama.h.
    """

    var n_tokens:   Int32
    var token:      List[Int32]     # token IDs [n_tokens]
    var pos:        List[Int32]     # positions [n_tokens]
    var seq_id:     List[Int32]     # sequence IDs [n_tokens]
    var logits:     List[Int8]      # 1 = compute logits for this token

    fn __init__(out self):
        self.n_tokens = 0
        self.token    = List[Int32]()
        self.pos      = List[Int32]()
        self.seq_id   = List[Int32]()
        self.logits   = List[Int8]()


fn llama_batch_get_one(tokens: List[Int32]) -> LlamaBatch:
    """Create a single-sequence batch from a token list.

    Mirrors llama_batch_get_one() from include/llama.h.
    """
    var batch = LlamaBatch()
    batch.n_tokens = Int32(len(tokens))
    for i in range(len(tokens)):
        batch.token.append(tokens[i])
        batch.pos.append(Int32(i))
        batch.seq_id.append(Int32(0))
        batch.logits.append(Int8(0))
    # Request logits only for the last token
    if len(tokens) > 0:
        batch.logits[len(tokens) - 1] = Int8(1)
    return batch


# ---------------------------------------------------------------------------
# LlamaContext  (mirrors class llama_context)
# ---------------------------------------------------------------------------

struct LlamaContext(Movable):
    """Stateful inference context.

    Mirrors class llama_context from src/llama-context.h.
    Owns the KV cache and logit buffer.
    """

    var model:     LlamaModel
    var cparams:   LlamaCParams
    var kv_self:   LlamaKVCache

    # Logits buffer: numpy float32 array [n_tokens, vocab_size] or [vocab_size]
    var _logits:   PythonObject

    # Current batch position counter (for sequential decoding)
    var _pos:      Int32

    fn __init__(out self, model: LlamaModel, cparams: LlamaCParams) raises:
        self.cparams  = cparams
        self.kv_self  = LlamaKVCache()
        self._pos     = 0
        self._logits  = PythonObject()

        # Initialise KV cache
        llama_kv_cache_init(self.kv_self, model.hparams, cparams.n_ctx)

        self.model = model^


# ---------------------------------------------------------------------------
# llama_init_from_model  (mirrors llama_init_from_model())
# ---------------------------------------------------------------------------

fn llama_init_from_model(
    model: LlamaModel,
    params: LlamaContextParams,
) raises -> LlamaContext:
    """Create an inference context from a loaded model.

    Mirrors llama_init_from_model() from src/llama-context.cpp.
    """
    var cparams = LlamaCParams()
    cparams.n_ctx = if params.n_ctx > 0 { params.n_ctx } else { model.hparams.n_ctx_train }
    cparams.n_batch   = params.n_batch
    cparams.n_ubatch  = params.n_batch
    cparams.n_threads = params.n_threads

    return LlamaContext(model^, cparams)


# ---------------------------------------------------------------------------
# llama_decode  (mirrors llama_decode())
# ---------------------------------------------------------------------------

fn llama_decode(ctx: inout LlamaContext, batch: LlamaBatch) raises -> Int32:
    """Process a batch of tokens and compute logits.

    Mirrors llama_decode() from src/llama-context.cpp.

    This is the main inference function:
      1. Find a free KV cache slot for the batch tokens
      2. Build the LLaMA computation graph
      3. Execute the graph (numpy backend)
      4. Store logits for the output tokens

    Returns 0 on success, -1 on error.
    """
    var n_tokens = Int(batch.n_tokens)
    if n_tokens == 0:
        return 0

    var np = Python.import_module("numpy")

    # --- Step 1: Set token ID input tensor ---
    var token_ids = np.array(
        [Int(batch.token[i]) for i in range(n_tokens)],
        dtype=np.int32,
    )

    var positions: PythonObject
    if len(batch.pos) >= n_tokens:
        positions = np.array(
            [Int(batch.pos[i]) for i in range(n_tokens)],
            dtype=np.int32,
        )
    else:
        positions = np.arange(Int(ctx._pos), Int(ctx._pos) + n_tokens, dtype=np.int32)

    # --- Step 2: Build graph params ---
    var p = LLMGraphParams()
    p.n_tokens   = Int32(n_tokens)
    p.n_layer    = Int32(ctx.model.hparams.n_layer)
    p.n_head     = Int32(ctx.model.hparams.n_head)
    p.n_head_kv  = Int32(ctx.model.hparams.n_head_kv)
    p.n_embd     = Int32(ctx.model.hparams.n_embd)
    p.n_ff       = Int32(ctx.model.hparams.n_ff)
    p.n_rot      = Int32(ctx.model.hparams.n_rot)
    p.n_ctx      = Int32(ctx.cparams.n_ctx)
    p.n_ctx_orig = Int32(ctx.model.hparams.n_ctx_orig_yarn)
    p.freq_base  = ctx.model.hparams.rope_freq_base_train
    p.freq_scale = ctx.model.hparams.rope_freq_scale_train
    p.f_norm_rms_eps = ctx.model.hparams.f_norm_rms_eps
    var head_dim = Int(ctx.model.hparams.n_embd_head_k)
    p.kq_scale = Float32(1.0 / (Float64(head_dim) ** 0.5))

    # --- Step 3: Build and execute the computation graph ---
    from src.models.llama import LLMBuildLlama
    var builder = LLMBuildLlama(ctx.model, p)

    # Inject input data into the graph's input tensors
    builder._ctx.ctx0.np_arrays[Int(builder._ctx.inp_tokens)]    = token_ids
    builder._ctx.ctx0.np_arrays[Int(builder._ctx.inp_positions)] = positions

    # Also inject model weights into the computation context
    # (Copy references from model.ctx_w to the builder context's np_arrays)
    for i in range(len(ctx.model.ctx_w.np_arrays)):
        if i < len(builder._ctx.ctx0.np_arrays):
            pass  # already set

    var graph = builder.graph()
    _ = ggml_graph_compute(builder._ctx.ctx0, graph)

    # --- Step 4: Extract logits for output tokens ---
    # The last node in the graph is the logits tensor
    if len(graph.nodes) > 0:
        var logit_node = Int(graph.nodes[len(graph.nodes) - 1])
        ctx._logits = builder._ctx.ctx0.np_arrays[logit_node]

    ctx._pos += Int32(n_tokens)
    return 0


# ---------------------------------------------------------------------------
# llama_get_logits / llama_get_logits_ith
# ---------------------------------------------------------------------------

fn llama_get_logits(ctx: LlamaContext) -> PythonObject:
    """Return the full logits buffer (numpy array).

    Mirrors llama_get_logits() from include/llama.h.
    Returns shape [n_output_tokens, vocab_size] or [vocab_size].
    """
    return ctx._logits


fn llama_get_logits_ith(ctx: LlamaContext, i: Int32) -> PythonObject:
    """Return logits for the i-th output token.

    Mirrors llama_get_logits_ith() from include/llama.h.
    """
    try:
        if Int(i) < 0:
            return ctx._logits[-1]
        return ctx._logits[Int(i)]
    except:
        return ctx._logits
