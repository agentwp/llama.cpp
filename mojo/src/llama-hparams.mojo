"""
llama-hparams — Mojo port of src/llama-hparams.h / src/llama-hparams.cpp

Defines struct LlamaHParams, which holds all model hyperparameters
extracted from a GGUF file's metadata.

Mirrors struct llama_hparams from src/llama-hparams.h.
"""

# ---------------------------------------------------------------------------
# llama_rope_type  (mirrors enum llama_rope_type)
# ---------------------------------------------------------------------------

alias LLAMA_ROPE_TYPE_NONE   = -1
alias LLAMA_ROPE_TYPE_NORM   = 0
alias LLAMA_ROPE_TYPE_NEOX   = 2
alias LLAMA_ROPE_TYPE_MROPE  = 8
alias LLAMA_ROPE_TYPE_VISION = 24

# ---------------------------------------------------------------------------
# llama_rope_scaling_type  (mirrors enum llama_rope_scaling_type)
# ---------------------------------------------------------------------------

alias LLAMA_ROPE_SCALING_TYPE_NONE        = -1
alias LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED =  0
alias LLAMA_ROPE_SCALING_TYPE_LINEAR      =  1
alias LLAMA_ROPE_SCALING_TYPE_YARN        =  2
alias LLAMA_ROPE_SCALING_TYPE_LONGROPE    =  3
alias LLAMA_ROPE_SCALING_TYPE_MAX_VALUE   =  3

# ---------------------------------------------------------------------------
# llama_swa_type  (mirrors enum llama_swa_type)
# ---------------------------------------------------------------------------

alias LLAMA_SWA_TYPE_NONE      = 0
alias LLAMA_SWA_TYPE_STANDARD  = 1
alias LLAMA_SWA_TYPE_CHUNKED   = 2
alias LLAMA_SWA_TYPE_SYMMETRIC = 3

# ---------------------------------------------------------------------------
# llama_expert_gating_func_type
# ---------------------------------------------------------------------------

alias LLAMA_EXPERT_GATING_FUNC_TYPE_NONE           = 0
alias LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX        = 1
alias LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID        = 2
alias LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT = 3

alias LLAMA_MAX_LAYERS  = 512
alias LLAMA_MAX_EXPERTS = 512

# ---------------------------------------------------------------------------
# LlamaHParams  (mirrors struct llama_hparams)
# ---------------------------------------------------------------------------

struct LlamaHParams(Copyable, Movable):
    """Model hyperparameters extracted from a GGUF file.

    Mirrors struct llama_hparams from src/llama-hparams.h.
    Only the most common fields are included; exotic architecture fields
    (RWKV, WavTokenizer, etc.) are added as needed.
    """

    var vocab_only:       Bool
    var no_alloc:         Bool
    var rope_finetuned:   Bool

    # Model dimensions
    var n_ctx_train:      UInt32  # training context length
    var n_embd:           UInt32  # embedding / hidden dimension
    var n_layer:          UInt32  # number of transformer layers
    var n_rot:            UInt32  # number of rotary dimensions
    var n_embd_head_k:    UInt32  # key head dimension (d_k)
    var n_embd_head_v:    UInt32  # value head dimension (d_v)

    # Attention head counts (per-layer arrays simplified to scalar for LLaMA)
    var n_head:           UInt32  # number of query heads
    var n_head_kv:        UInt32  # number of key/value heads (GQA)

    # FFN
    var n_ff:             UInt32  # feed-forward hidden dimension

    # MoE
    var n_expert:         UInt32  # total experts
    var n_expert_used:    UInt32  # active experts per token

    # Normalisation epsilon
    var f_norm_eps:       Float32
    var f_norm_rms_eps:   Float32

    # Attention logit softcapping (Gemma/Llama4)
    var f_attn_logit_softcapping: Float32
    var f_final_logit_softcapping: Float32
    var f_attention_scale: Float32

    # RoPE parameters
    var rope_freq_base_train:   Float32
    var rope_freq_scale_train:  Float32
    var n_ctx_orig_yarn:        UInt32
    var rope_yarn_log_mul:      Float32

    # YaRN parameters
    var yarn_ext_factor:  Float32
    var yarn_attn_factor: Float32
    var yarn_beta_fast:   Float32
    var yarn_beta_slow:   Float32

    # Flags
    var causal_attn:   Bool
    var use_alibi:     Bool
    var attn_soft_cap: Bool
    var use_kq_norm:   Bool

    # RoPE type and scaling
    var rope_type:               Int32
    var rope_scaling_type_train: Int32

    # Sliding window attention
    var swa_type: Int32
    var n_swa:    UInt32

    fn __init__(out self):
        self.vocab_only      = False
        self.no_alloc        = False
        self.rope_finetuned  = False
        self.n_ctx_train     = 4096
        self.n_embd          = 4096
        self.n_layer         = 32
        self.n_rot           = 128
        self.n_embd_head_k   = 128
        self.n_embd_head_v   = 128
        self.n_head          = 32
        self.n_head_kv       = 32
        self.n_ff            = 11008
        self.n_expert        = 0
        self.n_expert_used   = 0
        self.f_norm_eps          = 1e-5
        self.f_norm_rms_eps      = 1e-5
        self.f_attn_logit_softcapping  = 50.0
        self.f_final_logit_softcapping = 30.0
        self.f_attention_scale         = 0.0
        self.rope_freq_base_train  = 10000.0
        self.rope_freq_scale_train = 1.0
        self.n_ctx_orig_yarn       = 0
        self.rope_yarn_log_mul     = 0.0
        self.yarn_ext_factor  = -1.0
        self.yarn_attn_factor =  1.0
        self.yarn_beta_fast   = 32.0
        self.yarn_beta_slow   =  1.0
        self.causal_attn   = True
        self.use_alibi     = False
        self.attn_soft_cap = False
        self.use_kq_norm   = False
        self.rope_type               = LLAMA_ROPE_TYPE_NONE
        self.rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED
        self.swa_type = LLAMA_SWA_TYPE_NONE
        self.n_swa    = 0

    fn n_gqa(self) -> UInt32:
        """Grouped query attention ratio: n_head // n_head_kv."""
        if self.n_head_kv == 0:
            return 0
        return self.n_head // self.n_head_kv

    fn n_embd_k_gqa(self) -> UInt32:
        """Total key embedding dimension across all KV heads."""
        return self.n_embd_head_k * self.n_head_kv

    fn n_embd_v_gqa(self) -> UInt32:
        """Total value embedding dimension across all KV heads."""
        return self.n_embd_head_v * self.n_head_kv
