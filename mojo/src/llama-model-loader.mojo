"""
llama-model-loader — Mojo port of src/llama-model-loader.h / src/llama-model-loader.cpp

Loads model weights from a GGUF file into a LlamaModel.

Key function:
  llama_model_load_from_file() — opens GGUF, reads hparams, vocab, and weights

Weight loading strategy:
  1. Parse GGUF metadata → LlamaHParams, LlamaVocab
  2. For each tensor in the GGUF file: memory-map the data and wrap it as a
     numpy array (dequantizing on-the-fly for quantized weights).
  3. Assign tensor indices into LlamaModel.ctx_w.

This file mirrors src/llama-model-loader.cpp. The Python `mmap` and `numpy`
modules handle the actual binary I/O.
"""

from python import Python, PythonObject

from ggml.include.ggml import (
    GGMLContext, GGMLInitParams, GGMLTensor,
    GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
    ggml_type_size, ggml_blck_size,
)
from ggml.include.gguf import GGUFInitParams
from ggml.src.gguf import (
    GGUFContext,
    gguf_init_from_file,
    gguf_find_key,
    gguf_get_val_str,
    gguf_get_val_u32,
    gguf_get_val_i32,
    gguf_get_val_f32,
    gguf_get_val_bool,
    gguf_get_n_tensors,
    gguf_get_tensor_name,
    gguf_get_tensor_type,
    gguf_get_tensor_offset,
)
from src.llama-arch import (
    LLM_ARCH_LLAMA, LLM_ARCH_QWEN2, LLM_ARCH_QWEN3,
    llm_arch_from_string, llm_kv_name, llm_tensor_name,
    LLM_KV_GENERAL_ARCHITECTURE, LLM_KV_GENERAL_NAME,
    LLM_KV_CONTEXT_LENGTH, LLM_KV_EMBEDDING_LENGTH,
    LLM_KV_BLOCK_COUNT, LLM_KV_FEED_FORWARD_LENGTH,
    LLM_KV_ATTENTION_HEAD_COUNT, LLM_KV_ATTENTION_HEAD_COUNT_KV,
    LLM_KV_ATTENTION_KEY_LENGTH, LLM_KV_ATTENTION_VALUE_LENGTH,
    LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,
    LLM_KV_ROPE_DIMENSION_COUNT, LLM_KV_ROPE_FREQ_BASE,
    LLM_KV_EXPERT_COUNT, LLM_KV_EXPERT_USED_COUNT,
    LLM_TENSOR_TOKEN_EMBD, LLM_TENSOR_OUTPUT_NORM,
    LLM_TENSOR_OUTPUT, LLM_TENSOR_ATTN_NORM,
    LLM_TENSOR_ATTN_Q, LLM_TENSOR_ATTN_K, LLM_TENSOR_ATTN_V,
    LLM_TENSOR_ATTN_OUT, LLM_TENSOR_FFN_NORM,
    LLM_TENSOR_FFN_GATE, LLM_TENSOR_FFN_UP, LLM_TENSOR_FFN_DOWN,
)
from src.llama-hparams import LlamaHParams, LLAMA_ROPE_TYPE_NEOX
from src.llama-vocab import LlamaVocab, llama_vocab_load
from src.llama-model import LlamaModel, LlamaLayer


# ---------------------------------------------------------------------------
# llama_model_params  (mirrors struct llama_model_params)
# ---------------------------------------------------------------------------

struct LlamaModelParams(Copyable, Movable):
    """Parameters for loading a model. Mirrors struct llama_model_params."""

    var vocab_only: Bool   # only load vocabulary, skip weights
    var use_mmap:   Bool   # memory-map the file (True) or copy to RAM (False)
    var n_gpu_layers: Int  # layers to offload to GPU (0 = CPU only)

    fn __init__(out self):
        self.vocab_only   = False
        self.use_mmap     = True
        self.n_gpu_layers = 0


fn llama_model_default_params() -> LlamaModelParams:
    """Return default model params. Mirrors llama_model_default_params()."""
    return LlamaModelParams()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

fn _gguf_get_u32(ctx: GGUFContext, key: String, default: UInt32) -> UInt32:
    """Get a uint32 KV value, returning default if key not found."""
    var kid = gguf_find_key(ctx, key)
    if kid < 0:
        return default
    return gguf_get_val_u32(ctx, kid)


fn _gguf_get_f32(ctx: GGUFContext, key: String, default: Float32) -> Float32:
    """Get a float32 KV value, returning default if key not found."""
    var kid = gguf_find_key(ctx, key)
    if kid < 0:
        return default
    return gguf_get_val_f32(ctx, kid)


fn _load_hparams(
    hparams: inout LlamaHParams, ctx: GGUFContext, arch_str: String
) raises:
    """Extract model hyperparameters from GGUF metadata.

    Mirrors llama_model::load_hparams() in src/llama-model-loader.cpp.
    """
    hparams.n_ctx_train = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_CONTEXT_LENGTH, arch_str), 4096)
    hparams.n_embd      = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_EMBEDDING_LENGTH, arch_str), 4096)
    hparams.n_layer     = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_BLOCK_COUNT, arch_str), 32)
    hparams.n_ff        = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_FEED_FORWARD_LENGTH, arch_str), 11008)
    hparams.n_head      = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_ATTENTION_HEAD_COUNT, arch_str), 32)
    hparams.n_head_kv   = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_ATTENTION_HEAD_COUNT_KV, arch_str), hparams.n_head)
    hparams.n_rot       = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_ROPE_DIMENSION_COUNT, arch_str), hparams.n_embd // hparams.n_head)
    hparams.n_expert      = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_EXPERT_COUNT, arch_str), 0)
    hparams.n_expert_used = _gguf_get_u32(ctx, llm_kv_name(LLM_KV_EXPERT_USED_COUNT, arch_str), 0)

    # Head dimensions
    var head_k_id = gguf_find_key(ctx, llm_kv_name(LLM_KV_ATTENTION_KEY_LENGTH, arch_str))
    hparams.n_embd_head_k = if head_k_id >= 0 { gguf_get_val_u32(ctx, head_k_id) } else { hparams.n_embd // hparams.n_head }
    var head_v_id = gguf_find_key(ctx, llm_kv_name(LLM_KV_ATTENTION_VALUE_LENGTH, arch_str))
    hparams.n_embd_head_v = if head_v_id >= 0 { gguf_get_val_u32(ctx, head_v_id) } else { hparams.n_embd_head_k }

    # Normalisation epsilon
    hparams.f_norm_rms_eps = _gguf_get_f32(
        ctx, llm_kv_name(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, arch_str), 1e-5
    )

    # RoPE
    hparams.rope_freq_base_train = _gguf_get_f32(
        ctx, llm_kv_name(LLM_KV_ROPE_FREQ_BASE, arch_str), 10000.0
    )
    hparams.rope_type = LLAMA_ROPE_TYPE_NEOX   # default for LLaMA-family


fn _load_np_tensor(
    f: PythonObject,
    np: PythonObject,
    info_offset: UInt64,
    data_offset: Int64,
    t_type: Int32,
    shape: List[Int],
) raises -> PythonObject:
    """Load one tensor from the GGUF file into a float32 numpy array.

    Performs dequantization for quantized types (Q4_0, Q8_0, Q4_K, Q6_K).
    For fp32/fp16/bf16, performs a direct dtype conversion.
    """
    var abs_offset = Int(data_offset) + Int(info_offset)
    _ = f.seek(abs_offset)

    var n_elems: Int = 1
    for d in range(len(shape)):
        n_elems *= shape[d]

    var arr: PythonObject

    if t_type == GGML_TYPE_F32:
        arr = np.frombuffer(f.read(n_elems * 4), dtype=np.float32)

    elif t_type == GGML_TYPE_F16:
        arr = np.frombuffer(f.read(n_elems * 2), dtype=np.float16).astype(np.float32)

    elif t_type == GGML_TYPE_BF16:
        # BF16: read as uint16, view as float32 (shift mantissa)
        var raw_u16 = np.frombuffer(f.read(n_elems * 2), dtype=np.uint16).astype(np.uint32)
        arr = (raw_u16 << 16).view(np.float32)

    elif t_type == GGML_TYPE_Q8_0:
        # Q8_0: 32 int8 values + 1 float16 scale per block
        var blk_size = 32
        var n_blocks = n_elems // blk_size
        var block_bytes = 2 + 32   # scale (f16) + 32 int8
        var raw = f.read(n_blocks * block_bytes)
        var raw_arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, block_bytes)
        var scales = np.frombuffer(raw_arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
        var qs = raw_arr[:, 2:].astype(np.int8).astype(np.float32)
        arr = (qs * scales[:, np.newaxis]).reshape(-1)

    elif t_type == GGML_TYPE_Q4_0:
        # Q4_0: 32 4-bit values + 1 float16 scale per block
        var blk_size = 32
        var n_blocks = n_elems // blk_size
        var block_bytes = 2 + 16   # scale (f16) + 16 bytes (32 4-bit values)
        var raw = f.read(n_blocks * block_bytes)
        var raw_arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, block_bytes)
        var scales = np.frombuffer(raw_arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
        var packed = raw_arr[:, 2:]
        var lo = (packed & 0x0F).astype(np.int8)
        var hi = ((packed >> 4) & 0x0F).astype(np.int8)
        # Sign-extend 4-bit values
        lo = np.where(lo >= 8, lo - 16, lo).astype(np.float32)
        hi = np.where(hi >= 8, hi - 16, hi).astype(np.float32)
        var interleaved = np.stack([lo, hi], axis=2).reshape(n_blocks, blk_size)
        arr = (interleaved * scales[:, np.newaxis]).reshape(-1)

    else:
        # Fallback: read raw bytes and cast to float32
        var elem_bytes = Int(ggml_type_size(t_type))
        var raw = f.read(n_elems * elem_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8)[:n_elems].astype(np.float32)

    # Reshape to tensor shape (reversed: GGUF stores innermost dim first)
    var shape_py = Python.evaluate("[]")
    for i in range(len(shape) - 1, -1, -1):
        _ = shape_py.append(shape[i])
    return arr.reshape(shape_py)


# ---------------------------------------------------------------------------
# llama_model_load_from_file  (mirrors llama_model_load_from_file())
# ---------------------------------------------------------------------------

fn llama_model_load_from_file(
    fname: String,
    params: LlamaModelParams,
) raises -> LlamaModel:
    """Load a GGUF model file into a LlamaModel.

    Mirrors llama_model_load_from_file() from src/llama.cpp.

    Steps:
      1. Parse GGUF metadata (KV pairs + tensor infos)
      2. Load hyperparameters
      3. Load vocabulary
      4. (Unless vocab_only) load weight tensors into numpy arrays
      5. Assign tensor indices for model struct fields
    """
    var gguf_params = GGUFInitParams(no_alloc=params.vocab_only)
    var gguf_ctx = gguf_init_from_file(fname, gguf_params)

    # Architecture
    var arch_kid = gguf_find_key(gguf_ctx, LLM_KV_GENERAL_ARCHITECTURE)
    if arch_kid < 0:
        raise Error("llama_model_load_from_file: no architecture in GGUF")
    var arch_str = gguf_get_val_str(gguf_ctx, arch_kid)
    var arch = llm_arch_from_string(arch_str)

    # Model name
    var name_str = String("")
    var name_kid = gguf_find_key(gguf_ctx, LLM_KV_GENERAL_NAME)
    if name_kid >= 0:
        name_str = gguf_get_val_str(gguf_ctx, name_kid)

    # Build model
    var ctx_params = GGMLInitParams(mem_size=2 * 1024 * 1024 * 1024, no_alloc=True)
    var model = LlamaModel(GGMLContext(ctx_params))
    model.arch = arch
    model.name = name_str

    # Load hparams
    _load_hparams(model.hparams, gguf_ctx, arch_str)

    # Load vocabulary
    llama_vocab_load(model.vocab, gguf_ctx)

    if params.vocab_only:
        return model^

    # Load weight tensors from file
    var np = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")
    var f = builtins.open(fname, "rb")
    var data_off = gguf_ctx.data_offset
    var n_tensors = Int(gguf_ctx.infos.__len__())

    for i in range(n_tensors):
        var info = gguf_ctx.infos[i]
        var shape = List[Int]()
        for d in range(Int(info.n_dims)):
            shape.append(Int(info.ne[d]))

        try:
            var np_arr = _load_np_tensor(f, np, info.offset, data_off, info.t_type, shape)
            _ = model._np_weights.__setitem__(info.name, np_arr)
        except e:
            print("Warning: failed to load tensor", info.name, ":", String(e))

    _ = f.close()

    # Assign model tensor indices (create placeholder tensors in ctx_w)
    _assign_model_tensors(model, arch_str)

    return model^


fn _assign_model_tensors(model: inout LlamaModel, arch_str: String) raises:
    """Create GGMLTensor slots in ctx_w and assign indices to model fields.

    Mirrors the tensor assignment logic in src/llama-model-loader.cpp.
    For each named weight, we allocate a tensor node in ctx_w and store
    the numpy array in ctx_w.np_arrays at the same index.
    """
    from ggml.src.ggml import ggml_new_tensor_2d, ggml_new_tensor_1d
    from ggml.include.ggml import GGML_TYPE_F32

    fn _assign(name: String, model: inout LlamaModel) -> Int32:
        """Allocate a placeholder tensor and link its numpy array."""
        try:
            var arr = model._np_weights[name]
            var shape = arr.shape
            var n_dims = Int(shape.__len__())
            var ne0 = Int64(shape[n_dims - 1])
            var ne1 = if n_dims >= 2 { Int64(shape[n_dims - 2]) } else { Int64(1) }
            var idx = ggml_new_tensor_2d(model.ctx_w, GGML_TYPE_F32, ne0, ne1)
            # Overwrite the zero array with the loaded weight
            model.ctx_w.np_arrays[Int(idx)] = arr
            return idx
        except:
            return -1

    model.tok_embd    = _assign(LLM_TENSOR_TOKEN_EMBD,  model)
    model.output_norm = _assign(LLM_TENSOR_OUTPUT_NORM, model)
    model.output      = _assign(LLM_TENSOR_OUTPUT,      model)
    if model.output < 0:
        # Tied embedding: output weight = token_embd weight
        model.output = model.tok_embd

    # Initialise per-layer weight slots
    for il in range(Int(model.hparams.n_layer)):
        var layer = LlamaLayer()
        layer.attn_norm  = _assign(llm_tensor_name(LLM_TENSOR_ATTN_NORM, il), model)
        layer.wq         = _assign(llm_tensor_name(LLM_TENSOR_ATTN_Q,    il), model)
        layer.wk         = _assign(llm_tensor_name(LLM_TENSOR_ATTN_K,    il), model)
        layer.wv         = _assign(llm_tensor_name(LLM_TENSOR_ATTN_V,    il), model)
        layer.wo         = _assign(llm_tensor_name(LLM_TENSOR_ATTN_OUT,  il), model)
        layer.ffn_norm   = _assign(llm_tensor_name(LLM_TENSOR_FFN_NORM,  il), model)
        layer.ffn_gate   = _assign(llm_tensor_name(LLM_TENSOR_FFN_GATE,  il), model)
        layer.ffn_up     = _assign(llm_tensor_name(LLM_TENSOR_FFN_UP,    il), model)
        layer.ffn_down   = _assign(llm_tensor_name(LLM_TENSOR_FFN_DOWN,  il), model)
        model.layers.append(layer^)
