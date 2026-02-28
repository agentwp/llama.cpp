"""
llama-model — Mojo port of src/llama-model.h / src/llama-model.cpp

Defines the model weight containers:
  struct LlamaLayer  — per-transformer-layer weights (mirrors struct llama_layer)
  struct LlamaModel  — full model (mirrors struct llama_model)

Tensor indices (Int32) reference tensors in the GGMLContext weight context.
"""

from python import Python, PythonObject

from ggml.include.ggml import GGMLContext
from src.llama-hparams import LlamaHParams
from src.llama-vocab import LlamaVocab
from src.llama-arch import LLM_ARCH_LLAMA, LLM_ARCH_UNKNOWN

# ---------------------------------------------------------------------------
# LlamaLayer  (mirrors struct llama_layer)
# ---------------------------------------------------------------------------

struct LlamaLayer(Copyable, Movable):
    """Weights for a single transformer layer.

    Mirrors struct llama_layer from src/llama-model.h.
    Each field is a tensor index (Int32) referencing ctx_w, or -1 if absent.
    """

    # Attention
    var attn_norm:   Int32   # input layer norm weight
    var attn_norm_b: Int32   # input layer norm bias (optional)
    var wq:          Int32   # Q projection
    var wk:          Int32   # K projection
    var wv:          Int32   # V projection
    var wo:          Int32   # output projection
    var bq:          Int32   # Q bias (optional)
    var bk:          Int32   # K bias (optional)
    var bv:          Int32   # V bias (optional)
    var bo:          Int32   # output bias (optional)
    var attn_q_norm: Int32   # per-head Q norm (Llama4)
    var attn_k_norm: Int32   # per-head K norm

    # Feed-forward network
    var ffn_norm:       Int32  # FFN layer norm weight
    var ffn_norm_b:     Int32  # FFN layer norm bias (optional)
    var ffn_gate:       Int32  # gate projection (SwiGLU gate)
    var ffn_up:         Int32  # up projection
    var ffn_down:       Int32  # down projection
    var ffn_gate_b:     Int32  # gate bias (optional)
    var ffn_up_b:       Int32  # up bias (optional)
    var ffn_down_b:     Int32  # down bias (optional)
    var ffn_gate_inp:   Int32  # MoE router weight (-1 for dense)
    var ffn_gate_exps:  Int32  # MoE expert gate weights (-1 for dense)
    var ffn_up_exps:    Int32  # MoE expert up weights (-1 for dense)
    var ffn_down_exps:  Int32  # MoE expert down weights (-1 for dense)

    # RoPE frequency factors (LLaMA-3 long-context)
    var rope_long:   Int32
    var rope_short:  Int32

    fn __init__(out self):
        self.attn_norm   = -1
        self.attn_norm_b = -1
        self.wq          = -1
        self.wk          = -1
        self.wv          = -1
        self.wo          = -1
        self.bq          = -1
        self.bk          = -1
        self.bv          = -1
        self.bo          = -1
        self.attn_q_norm = -1
        self.attn_k_norm = -1
        self.ffn_norm      = -1
        self.ffn_norm_b    = -1
        self.ffn_gate      = -1
        self.ffn_up        = -1
        self.ffn_down      = -1
        self.ffn_gate_b    = -1
        self.ffn_up_b      = -1
        self.ffn_down_b    = -1
        self.ffn_gate_inp  = -1
        self.ffn_gate_exps = -1
        self.ffn_up_exps   = -1
        self.ffn_down_exps = -1
        self.rope_long   = -1
        self.rope_short  = -1


# ---------------------------------------------------------------------------
# LlamaModel  (mirrors struct llama_model)
# ---------------------------------------------------------------------------

struct LlamaModel(Movable):
    """Full model: hyperparameters, vocabulary, and all weight tensors.

    Mirrors struct llama_model from src/llama-model.h.

    Weight tensors are held in ctx_w (the GGMLContext used as a weight store).
    ctx_w uses no_alloc=False so numpy arrays are created for each weight.
    """

    var hparams: LlamaHParams
    var vocab:   LlamaVocab
    var arch:    Int32
    var name:    String

    # Special tensors (indices into ctx_w)
    var tok_embd:    Int32   # token embedding table
    var output_norm: Int32   # final RMS norm weight
    var output:      Int32   # LM head weight (may alias tok_embd for tied)

    # Per-layer weights
    var layers: List[LlamaLayer]

    # GGMLContext that owns all weight tensors
    var ctx_w: GGMLContext

    # numpy arrays for weights (loaded from GGUF file), keyed by tensor name
    # This allows lazy loading: we store the raw numpy arrays here before
    # assigning to tensor indices.
    var _np_weights: PythonObject   # Python dict: name -> numpy array

    fn __init__(out self, ctx_w: GGMLContext) raises:
        from ggml.include.ggml import GGMLInitParams
        self.hparams     = LlamaHParams()
        self.vocab       = LlamaVocab()
        self.arch        = LLM_ARCH_UNKNOWN
        self.name        = ""
        self.tok_embd    = -1
        self.output_norm = -1
        self.output      = -1
        self.layers      = List[LlamaLayer]()
        self.ctx_w       = ctx_w^
        self._np_weights = Python.evaluate("{}")

    fn get_rope_factors(self, il: Int) -> Int32:
        """Return the rope_factors tensor index for layer il, or -1.

        Mirrors llama_model::get_rope_factors() from src/llama-model.cpp.
        Used by the LLaMA-3 long-context rope scaling.
        """
        if il < len(self.layers):
            return self.layers[il].rope_long
        return -1
