"""
llama-graph — Mojo port of src/llama-graph.h / src/llama-graph.cpp

Provides the graph-building base class (llm_graph_context) that all model
architectures inherit from to construct their computation graphs.

Key enums:
  llm_ffn_op_type   — FFN activation type (SILU, GELU, RELU, …)
  llm_ffn_gate_type — FFN gate arrangement (SEQ or PAR)
  llm_norm_type     — normalisation type (LN, RMS, GROUP)

Key struct:
  LLMGraphContext   — mirrors class llm_graph_context
    Provides build_inp_embd(), build_norm(), build_attn(), build_ffn(),
    build_ffn_moe() methods used by model forward passes.
"""

from python import Python, PythonObject

from ggml.include.ggml import (
    GGMLContext,
    GGML_TYPE_F32,
    GGML_OP_NONE,
)
from ggml.src.ggml import (
    ggml_new_tensor_1d, ggml_new_tensor_2d,
    ggml_get_rows, ggml_mul_mat, ggml_add,
    ggml_rms_norm, ggml_mul, ggml_rope_ext,
    ggml_silu, ggml_gelu,
    ggml_reshape_3d, ggml_permute, ggml_flash_attn_ext,
    ggml_build_forward_expand, GGMLCGraph,
)
from src.llama-hparams import LlamaHParams
from src.llama-kv-cache import LlamaKVCache

# ---------------------------------------------------------------------------
# llm_ffn_op_type  (mirrors enum llm_ffn_op_type)
# ---------------------------------------------------------------------------

alias LLM_FFN_SILU     = 0
alias LLM_FFN_GELU     = 1
alias LLM_FFN_RELU     = 2
alias LLM_FFN_RELU_SQR = 3
alias LLM_FFN_SWIGLU   = 4

# ---------------------------------------------------------------------------
# llm_ffn_gate_type  (mirrors enum llm_ffn_gate_type)
# ---------------------------------------------------------------------------

alias LLM_FFN_SEQ = 0   # gate is applied sequentially (after up projection)
alias LLM_FFN_PAR = 1   # gate is parallel to up projection (SwiGLU)

# ---------------------------------------------------------------------------
# llm_norm_type  (mirrors enum llm_norm_type)
# ---------------------------------------------------------------------------

alias LLM_NORM     = 0
alias LLM_NORM_RMS = 1

# ---------------------------------------------------------------------------
# LLMGraphParams  (mirrors struct llm_graph_params)
# ---------------------------------------------------------------------------

struct LLMGraphParams(Copyable, Movable):
    """Parameters passed to graph-builder constructors.

    Mirrors struct llm_graph_params from src/llama-graph.h.
    """

    var n_tokens:   Int32   # total tokens in current batch
    var n_layer:    Int32
    var n_head:     Int32
    var n_head_kv:  Int32
    var n_embd:     Int32
    var n_ff:       Int32
    var n_rot:      Int32
    var n_ctx:      Int32
    var n_ctx_orig: Int32

    var freq_base:   Float32
    var freq_scale:  Float32
    var ext_factor:  Float32
    var attn_factor: Float32
    var beta_fast:   Float32
    var beta_slow:   Float32
    var rope_type:   Int32

    var kq_scale: Float32   # 1/sqrt(head_dim) for scaled dot-product
    var f_norm_rms_eps: Float32

    fn __init__(out self):
        self.n_tokens   = 0
        self.n_layer    = 32
        self.n_head     = 32
        self.n_head_kv  = 32
        self.n_embd     = 4096
        self.n_ff       = 11008
        self.n_rot      = 128
        self.n_ctx      = 4096
        self.n_ctx_orig = 4096
        self.freq_base   = 10000.0
        self.freq_scale  = 1.0
        self.ext_factor  = 0.0
        self.attn_factor = 1.0
        self.beta_fast   = 32.0
        self.beta_slow   = 1.0
        self.rope_type   = 0
        self.kq_scale         = 0.08838834764
        self.f_norm_rms_eps   = 1e-5


# ---------------------------------------------------------------------------
# LLMGraphContext  (mirrors class llm_graph_context)
# ---------------------------------------------------------------------------

struct LLMGraphContext(Movable):
    """Graph-building helper base shared by all model architectures.

    Mirrors class llm_graph_context from src/llama-graph.h.
    Provides helper methods that build sub-graphs for common operations:
      - build_inp_embd()    — token embedding lookup
      - build_norm()        — RMS or LayerNorm normalisation
      - build_lora_mm()     — matrix multiply (with optional LoRA, simplified here)
      - build_attn()        — full attention + KV store + output projection
      - build_ffn()         — feed-forward network (SwiGLU / GELU / SILU)
    """

    var params: LLMGraphParams
    var ctx0:   GGMLContext   # computation context (arena for ops)
    var gf:     GGMLCGraph    # the forward graph being built

    # Current KV cache pointer (set before each forward call)
    var kv_cache: LlamaKVCache

    # Input tensors (set at graph build time)
    var inp_tokens:     Int32   # [n_tokens] int32 token IDs
    var inp_positions:  Int32   # [n_tokens] int32 positions
    var inp_out_ids:    Int32   # [n_out] output token indices (-1 = all)

    fn __init__(out self, params: LLMGraphParams, ctx0: GGMLContext) raises:
        self.params       = params
        self.ctx0         = ctx0^
        self.gf           = GGMLCGraph()
        self.kv_cache     = LlamaKVCache()
        self.inp_tokens    = -1
        self.inp_positions = -1
        self.inp_out_ids   = -1

    # -----------------------------------------------------------------------
    # build_inp_embd  — mirrors llm_graph_context::build_inp_embd()
    # -----------------------------------------------------------------------

    fn build_inp_embd(self: inout Self, tok_embd: Int32) raises -> Int32:
        """Token embedding lookup.

        Performs: result = tok_embd[inp_tokens]
        Mirrors build_inp_embd() from src/llama-graph.cpp.
        """
        return ggml_get_rows(self.ctx0, tok_embd, self.inp_tokens)

    # -----------------------------------------------------------------------
    # build_inp_pos  — mirrors llm_graph_context::build_inp_pos()
    # -----------------------------------------------------------------------

    fn build_inp_pos(self: inout Self) raises -> Int32:
        """Return the positions input tensor."""
        return self.inp_positions

    # -----------------------------------------------------------------------
    # build_norm  — mirrors llm_graph_context::build_norm()
    # -----------------------------------------------------------------------

    fn build_norm(
        self: inout Self,
        cur: Int32,
        mw: Int32,       # norm weight tensor (-1 = no weight scaling)
        mb: Int32,       # norm bias tensor (-1 = no bias)
        norm_type: Int32,
        il: Int32,
    ) raises -> Int32:
        """Apply layer normalisation.

        Mirrors build_norm() from src/llama-graph.cpp.
        Supports LLM_NORM_RMS (RMSNorm) only for now.
        """
        var result: Int32

        if norm_type == LLM_NORM_RMS:
            result = ggml_rms_norm(self.ctx0, cur, self.params.f_norm_rms_eps)
        else:
            # Layer norm: not yet implemented, fall through to identity
            result = cur

        # Scale by weight: result *= mw
        if mw >= 0:
            result = ggml_mul(self.ctx0, result, mw)

        # Add bias: result += mb
        if mb >= 0:
            result = ggml_add(self.ctx0, result, mb)

        return result

    # -----------------------------------------------------------------------
    # build_lora_mm  — mirrors llm_graph_context::build_lora_mm()
    # -----------------------------------------------------------------------

    fn build_lora_mm(
        self: inout Self,
        weight: Int32,
        input: Int32,
    ) raises -> Int32:
        """Matrix multiply: result = input · weightᵀ.

        Mirrors build_lora_mm() (no LoRA in this baseline port).
        """
        return ggml_mul_mat(self.ctx0, weight, input)

    # -----------------------------------------------------------------------
    # build_attn_inp_kv — mirrors build_attn_inp_kv()
    # -----------------------------------------------------------------------

    fn build_attn_inp_kv(self: inout Self) raises -> Int32:
        """Return the KV cache context placeholder."""
        return -1   # placeholder; KV cache is accessed directly

    # -----------------------------------------------------------------------
    # build_attn  — mirrors llm_graph_context::build_attn()
    # -----------------------------------------------------------------------

    fn build_attn(
        self: inout Self,
        _inp_attn:   Int32,   # ignored (KV cache handled externally)
        wo:          Int32,   # output projection weight
        bo:          Int32,   # output projection bias (-1 = none)
        q:           Int32,   # query tensor
        k:           Int32,   # key tensor
        v:           Int32,   # value tensor
        kq_mask:     Int32,   # attention mask (-1 = causal)
        kq_b:        Int32,   # alibi bias (-1 = none)
        v_mla:       Int32,   # MLA value (-1 = standard)
        kq_scale:    Float32,
        il:          Int32,
    ) raises -> Int32:
        """Build the attention sub-graph.

        Mirrors build_attn() from src/llama-graph.cpp.
        Uses Flash Attention (ggml_flash_attn_ext) when available.
        """
        # Flash attention: Q/K/V → attended output
        var attn_out = ggml_flash_attn_ext(
            self.ctx0, q, k, v, kq_mask, kq_scale, 0.0, 0.0
        )

        # Output projection
        var flat = ggml_reshape_3d(
            self.ctx0, attn_out,
            Int64(self.params.n_embd), Int64(1), Int64(self.params.n_tokens)
        )
        var result = ggml_mul_mat(self.ctx0, wo, flat)
        if bo >= 0:
            result = ggml_add(self.ctx0, result, bo)
        return result

    # -----------------------------------------------------------------------
    # build_ffn  — mirrors llm_graph_context::build_ffn()
    # -----------------------------------------------------------------------

    fn build_ffn(
        self: inout Self,
        cur:      Int32,   # input
        up_w:     Int32,   # up-projection weight
        up_b:     Int32,   # up-projection bias (-1 = none)
        up_s:     Int32,   # up scale (-1)
        gate_w:   Int32,   # gate weight (-1 for non-gated FFN)
        gate_b:   Int32,   # gate bias (-1 = none)
        gate_s:   Int32,   # gate scale (-1)
        down_w:   Int32,   # down-projection weight
        down_b:   Int32,   # down-projection bias (-1 = none)
        down_s:   Int32,   # down scale (-1)
        act_inp:  Int32,   # activation extra input (-1)
        ffn_op:   Int32,   # LLM_FFN_* activation type
        gate_type: Int32,  # LLM_FFN_SEQ or LLM_FFN_PAR
        il:       Int32,
    ) raises -> Int32:
        """Build the feed-forward sub-graph.

        Mirrors build_ffn() from src/llama-graph.cpp.
        Supports SwiGLU (LLM_FFN_SILU + LLM_FFN_PAR) and simple GELU/SILU.
        """
        var up = ggml_mul_mat(self.ctx0, up_w, cur)
        if up_b >= 0:
            up = ggml_add(self.ctx0, up, up_b)

        if gate_w >= 0 and gate_type == LLM_FFN_PAR:
            # SwiGLU: gate * silu(up)
            var gate = ggml_mul_mat(self.ctx0, gate_w, cur)
            if gate_b >= 0:
                gate = ggml_add(self.ctx0, gate, gate_b)
            if ffn_op == LLM_FFN_SILU:
                gate = ggml_silu(self.ctx0, gate)
            elif ffn_op == LLM_FFN_GELU:
                gate = ggml_gelu(self.ctx0, gate)
            up = ggml_mul(self.ctx0, up, gate)
        else:
            # Simple activation
            if ffn_op == LLM_FFN_SILU:
                up = ggml_silu(self.ctx0, up)
            elif ffn_op == LLM_FFN_GELU:
                up = ggml_gelu(self.ctx0, up)

        var result = ggml_mul_mat(self.ctx0, down_w, up)
        if down_b >= 0:
            result = ggml_add(self.ctx0, result, down_b)
        return result

    # -----------------------------------------------------------------------
    # build_cvec  — mirrors build_cvec() (control vector; identity here)
    # -----------------------------------------------------------------------

    fn build_cvec(self: inout Self, cur: Int32, il: Int32) raises -> Int32:
        """Apply control vector (not yet implemented; returns cur unchanged)."""
        return cur
