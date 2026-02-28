"""
llama-arch — Mojo port of src/llama-arch.h / src/llama-arch.cpp

Defines the enum of supported model architectures (llm_arch), the metadata
key strings (llm_kv), and tensor name patterns (llm_tensor).

Mirrors the constants declared in src/llama-arch.h.
"""

# ---------------------------------------------------------------------------
# llm_arch  (mirrors enum llm_arch)
# ---------------------------------------------------------------------------

alias LLM_ARCH_CLIP             = 0
alias LLM_ARCH_LLAMA            = 1
alias LLM_ARCH_LLAMA4           = 2
alias LLM_ARCH_DECI             = 3
alias LLM_ARCH_FALCON           = 4
alias LLM_ARCH_BAICHUAN         = 5
alias LLM_ARCH_GROK             = 6
alias LLM_ARCH_GPT2             = 7
alias LLM_ARCH_GPTJ             = 8
alias LLM_ARCH_GPTNEOX          = 9
alias LLM_ARCH_MPT              = 10
alias LLM_ARCH_STARCODER        = 11
alias LLM_ARCH_REFACT           = 12
alias LLM_ARCH_BERT             = 13
alias LLM_ARCH_BLOOM            = 14
alias LLM_ARCH_STABLELM         = 15
alias LLM_ARCH_QWEN             = 16
alias LLM_ARCH_QWEN2            = 17
alias LLM_ARCH_QWEN2MOE         = 18
alias LLM_ARCH_QWEN3            = 19
alias LLM_ARCH_QWEN3MOE         = 20
alias LLM_ARCH_PHI2             = 21
alias LLM_ARCH_PHI3             = 22
alias LLM_ARCH_GEMMA            = 23
alias LLM_ARCH_GEMMA2           = 24
alias LLM_ARCH_GEMMA3           = 25
alias LLM_ARCH_STARCODER2       = 26
alias LLM_ARCH_MAMBA            = 27
alias LLM_ARCH_JAMBA            = 28
alias LLM_ARCH_COMMAND_R        = 29
alias LLM_ARCH_COHERE2          = 30
alias LLM_ARCH_DBRX             = 31
alias LLM_ARCH_OLMO             = 32
alias LLM_ARCH_OLMO2            = 33
alias LLM_ARCH_DEEPSEEK         = 34
alias LLM_ARCH_DEEPSEEK2        = 35
alias LLM_ARCH_CHATGLM          = 36
alias LLM_ARCH_BITNET           = 37
alias LLM_ARCH_T5               = 38
alias LLM_ARCH_JAIS             = 39
alias LLM_ARCH_NEMOTRON         = 40
alias LLM_ARCH_EXAONE           = 41
alias LLM_ARCH_RWKV6            = 42
alias LLM_ARCH_RWKV7            = 43
alias LLM_ARCH_GRANITE          = 44
alias LLM_ARCH_CHAMELEON        = 45
alias LLM_ARCH_FALCON_H1        = 46
alias LLM_ARCH_MISTRAL3         = 47
alias LLM_ARCH_UNKNOWN          = 0xFFFF

# ---------------------------------------------------------------------------
# Architecture name lookup
# ---------------------------------------------------------------------------

fn llm_arch_from_string(arch_str: String) -> Int32:
    """Map a GGUF architecture string to an llm_arch constant.

    Mirrors the arch_info map in src/llama-arch.cpp.
    """
    if arch_str == "llama":         return LLM_ARCH_LLAMA
    if arch_str == "llama4":        return LLM_ARCH_LLAMA4
    if arch_str == "deci":          return LLM_ARCH_DECI
    if arch_str == "falcon":        return LLM_ARCH_FALCON
    if arch_str == "gpt2":          return LLM_ARCH_GPT2
    if arch_str == "gptj":          return LLM_ARCH_GPTJ
    if arch_str == "gptneox":       return LLM_ARCH_GPTNEOX
    if arch_str == "mpt":           return LLM_ARCH_MPT
    if arch_str == "baichuan":      return LLM_ARCH_BAICHUAN
    if arch_str == "starcoder":     return LLM_ARCH_STARCODER
    if arch_str == "refact":        return LLM_ARCH_REFACT
    if arch_str == "bert":          return LLM_ARCH_BERT
    if arch_str == "bloom":         return LLM_ARCH_BLOOM
    if arch_str == "stablelm":      return LLM_ARCH_STABLELM
    if arch_str == "qwen":          return LLM_ARCH_QWEN
    if arch_str == "qwen2":         return LLM_ARCH_QWEN2
    if arch_str == "qwen2moe":      return LLM_ARCH_QWEN2MOE
    if arch_str == "qwen3":         return LLM_ARCH_QWEN3
    if arch_str == "qwen3moe":      return LLM_ARCH_QWEN3MOE
    if arch_str == "phi2":          return LLM_ARCH_PHI2
    if arch_str == "phi3":          return LLM_ARCH_PHI3
    if arch_str == "gemma":         return LLM_ARCH_GEMMA
    if arch_str == "gemma2":        return LLM_ARCH_GEMMA2
    if arch_str == "gemma3":        return LLM_ARCH_GEMMA3
    if arch_str == "starcoder2":    return LLM_ARCH_STARCODER2
    if arch_str == "mamba":         return LLM_ARCH_MAMBA
    if arch_str == "jamba":         return LLM_ARCH_JAMBA
    if arch_str == "command-r":     return LLM_ARCH_COMMAND_R
    if arch_str == "cohere2":       return LLM_ARCH_COHERE2
    if arch_str == "dbrx":          return LLM_ARCH_DBRX
    if arch_str == "olmo":          return LLM_ARCH_OLMO
    if arch_str == "olmo2":         return LLM_ARCH_OLMO2
    if arch_str == "deepseek":      return LLM_ARCH_DEEPSEEK
    if arch_str == "deepseek2":     return LLM_ARCH_DEEPSEEK2
    if arch_str == "chatglm":       return LLM_ARCH_CHATGLM
    if arch_str == "bitnet":        return LLM_ARCH_BITNET
    if arch_str == "t5":            return LLM_ARCH_T5
    if arch_str == "jais":          return LLM_ARCH_JAIS
    if arch_str == "nemotron":      return LLM_ARCH_NEMOTRON
    if arch_str == "exaone":        return LLM_ARCH_EXAONE
    if arch_str == "rwkv6":         return LLM_ARCH_RWKV6
    if arch_str == "rwkv7":         return LLM_ARCH_RWKV7
    if arch_str == "granite":       return LLM_ARCH_GRANITE
    if arch_str == "chameleon":     return LLM_ARCH_CHAMELEON
    if arch_str == "falcon-h1":     return LLM_ARCH_FALCON_H1
    if arch_str == "mistral3":      return LLM_ARCH_MISTRAL3
    return LLM_ARCH_UNKNOWN

# ---------------------------------------------------------------------------
# LLM_KV — GGUF metadata key strings
# Mirrors the llm_kv enum and kv_info[] table in src/llama-arch.cpp
# ---------------------------------------------------------------------------

alias LLM_KV_GENERAL_ARCHITECTURE       = "general.architecture"
alias LLM_KV_GENERAL_TYPE               = "general.type"
alias LLM_KV_GENERAL_NAME               = "general.name"
alias LLM_KV_GENERAL_AUTHOR             = "general.author"
alias LLM_KV_GENERAL_QUANTIZATION_VERSION = "general.quantization_version"
alias LLM_KV_GENERAL_ALIGNMENT          = "general.alignment"
alias LLM_KV_GENERAL_FILE_TYPE          = "general.file_type"

# Context / training length
alias LLM_KV_CONTEXT_LENGTH             = "{arch}.context_length"
alias LLM_KV_EMBEDDING_LENGTH           = "{arch}.embedding_length"
alias LLM_KV_BLOCK_COUNT                = "{arch}.block_count"
alias LLM_KV_LEADING_DENSE_BLOCK_COUNT  = "{arch}.leading_dense_block_count"
alias LLM_KV_FEED_FORWARD_LENGTH        = "{arch}.feed_forward_length"
alias LLM_KV_EXPERT_COUNT               = "{arch}.expert_count"
alias LLM_KV_EXPERT_USED_COUNT          = "{arch}.expert_used_count"

# Attention
alias LLM_KV_ATTENTION_HEAD_COUNT       = "{arch}.attention.head_count"
alias LLM_KV_ATTENTION_HEAD_COUNT_KV    = "{arch}.attention.head_count_kv"
alias LLM_KV_ATTENTION_MAX_ALIBI_BIAS   = "{arch}.attention.max_alibi_bias"
alias LLM_KV_ATTENTION_CLAMP_KQV        = "{arch}.attention.clamp_kqv"
alias LLM_KV_ATTENTION_KEY_LENGTH       = "{arch}.attention.key_length"
alias LLM_KV_ATTENTION_VALUE_LENGTH     = "{arch}.attention.value_length"
alias LLM_KV_ATTENTION_LAYERNORM_EPS    = "{arch}.attention.layer_norm_epsilon"
alias LLM_KV_ATTENTION_LAYERNORM_RMS_EPS= "{arch}.attention.layer_norm_rms_epsilon"

# RoPE
alias LLM_KV_ROPE_DIMENSION_COUNT       = "{arch}.rope.dimension_count"
alias LLM_KV_ROPE_FREQ_BASE             = "{arch}.rope.freq_base"
alias LLM_KV_ROPE_SCALE_LINEAR          = "{arch}.rope.scale_linear"
alias LLM_KV_ROPE_SCALING_TYPE          = "{arch}.rope.scaling.type"
alias LLM_KV_ROPE_SCALING_FACTOR        = "{arch}.rope.scaling.factor"
alias LLM_KV_ROPE_SCALING_ORIG_CTX_LEN  = "{arch}.rope.scaling.original_context_length"
alias LLM_KV_ROPE_SCALING_FINETUNED     = "{arch}.rope.scaling.finetuned"

# Tokeniser
alias LLM_KV_TOKENIZER_MODEL            = "tokenizer.ggml.model"
alias LLM_KV_TOKENIZER_PRE              = "tokenizer.ggml.pre"
alias LLM_KV_TOKENIZER_LIST             = "tokenizer.ggml.tokens"
alias LLM_KV_TOKENIZER_TOKEN_TYPE       = "tokenizer.ggml.token_type"
alias LLM_KV_TOKENIZER_SCORES           = "tokenizer.ggml.scores"
alias LLM_KV_TOKENIZER_MERGES           = "tokenizer.ggml.merges"
alias LLM_KV_TOKENIZER_BOS_ID           = "tokenizer.ggml.bos_token_id"
alias LLM_KV_TOKENIZER_EOS_ID           = "tokenizer.ggml.eos_token_id"
alias LLM_KV_TOKENIZER_UNK_ID           = "tokenizer.ggml.unknown_token_id"
alias LLM_KV_TOKENIZER_SEP_ID           = "tokenizer.ggml.seperator_token_id"
alias LLM_KV_TOKENIZER_PAD_ID           = "tokenizer.ggml.padding_token_id"
alias LLM_KV_TOKENIZER_CHAT_TEMPLATE    = "tokenizer.chat_template"
alias LLM_KV_TOKENIZER_ADD_BOS          = "tokenizer.ggml.add_bos_token"
alias LLM_KV_TOKENIZER_ADD_EOS          = "tokenizer.ggml.add_eos_token"
alias LLM_KV_TOKENIZER_ADD_PREFIX       = "tokenizer.ggml.add_space_prefix"

# ---------------------------------------------------------------------------
# LLM_TENSOR — weight tensor name patterns
# Mirrors the tensor_info[] tables in src/llama-arch.cpp
# The "{arch}" and "{bid}" placeholders are substituted at load time.
# ---------------------------------------------------------------------------

alias LLM_TENSOR_TOKEN_EMBD             = "token_embd"
alias LLM_TENSOR_TOKEN_EMBD_NORM        = "token_embd_norm"
alias LLM_TENSOR_OUTPUT_NORM            = "output_norm"
alias LLM_TENSOR_OUTPUT                 = "output"
alias LLM_TENSOR_ATTN_NORM              = "blk.{bid}.attn_norm"
alias LLM_TENSOR_ATTN_Q                 = "blk.{bid}.attn_q"
alias LLM_TENSOR_ATTN_K                 = "blk.{bid}.attn_k"
alias LLM_TENSOR_ATTN_V                 = "blk.{bid}.attn_v"
alias LLM_TENSOR_ATTN_OUT               = "blk.{bid}.attn_output"
alias LLM_TENSOR_ATTN_Q_NORM            = "blk.{bid}.attn_q_norm"
alias LLM_TENSOR_ATTN_K_NORM            = "blk.{bid}.attn_k_norm"
alias LLM_TENSOR_FFN_NORM               = "blk.{bid}.ffn_norm"
alias LLM_TENSOR_FFN_GATE               = "blk.{bid}.ffn_gate"
alias LLM_TENSOR_FFN_UP                 = "blk.{bid}.ffn_up"
alias LLM_TENSOR_FFN_DOWN               = "blk.{bid}.ffn_down"
alias LLM_TENSOR_FFN_GATE_EXPS          = "blk.{bid}.ffn_gate_exps"
alias LLM_TENSOR_FFN_UP_EXPS            = "blk.{bid}.ffn_up_exps"
alias LLM_TENSOR_FFN_DOWN_EXPS          = "blk.{bid}.ffn_down_exps"
alias LLM_TENSOR_FFN_GATE_INP           = "blk.{bid}.ffn_gate_inp"
alias LLM_TENSOR_ROPE_FREQS             = "rope_freqs"
alias LLM_TENSOR_ROPE_FACTORS_LONG      = "rope_factors_long"
alias LLM_TENSOR_ROPE_FACTORS_SHORT     = "rope_factors_short"


fn llm_tensor_name(pattern: String, bid: Int) -> String:
    """Substitute {bid} placeholder in a tensor name pattern."""
    return pattern.replace("{bid}", String(bid))


fn llm_kv_name(pattern: String, arch: String) -> String:
    """Substitute {arch} placeholder in a KV key pattern."""
    return pattern.replace("{arch}", arch)
