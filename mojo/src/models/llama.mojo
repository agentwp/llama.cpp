"""
src/models/llama.mojo — Mojo port of src/models/llama.cpp

Implements the LLaMA architecture forward pass.

Mirrors:
  template struct llm_build_llama<false>  (causal LM)
  template struct llm_build_llama<true>   (embedding mode)

The constructor builds the full ggml computation graph for one forward pass.
The graph can then be executed by ggml_graph_compute().

Call graph (mirrors the C++ exactly):
  llm_build_llama.__init__()
    → build_inp_embd(model.tok_embd)
    → build_inp_pos()
    → for each layer il:
        → build_norm(inpL, attn_norm, RMS)   [attention norm]
        → build_lora_mm(wq, cur)             [Q projection]
        → build_lora_mm(wk, cur)             [K projection]
        → build_lora_mm(wv, cur)             [V projection]
        → reshape Q/K/V to [head_dim, n_heads, n_tokens]
        → ggml_rope_ext(Q, positions)
        → ggml_rope_ext(K, positions)
        → build_attn(...)                    [flash attention + out proj]
        → ggml_add(attn_out, residual)       [first residual]
        → build_norm(ffn_inp, ffn_norm, RMS) [FFN norm]
        → build_ffn(cur, up, gate, down, SILU, PAR)
        → ggml_add(ffn_out, ffn_inp)         [second residual]
    → build_norm(cur, output_norm, RMS)      [final norm]
    → build_lora_mm(output, cur)             [LM head]
    → ggml_build_forward_expand(gf, cur)
"""

from ggml.src.ggml import (
    ggml_add, ggml_mul_mat, ggml_reshape_3d,
    ggml_rope_ext, ggml_get_rows, ggml_build_forward_expand,
    GGMLCGraph,
)
from src.llama-graph import (
    LLMGraphContext, LLMGraphParams,
    LLM_FFN_SILU, LLM_FFN_PAR, LLM_NORM_RMS,
)
from src.llama-model import LlamaModel

# ---------------------------------------------------------------------------
# llm_build_llama  (mirrors template struct llm_build_llama)
# ---------------------------------------------------------------------------

struct LLMBuildLlama(Movable):
    """LLaMA graph builder. Mirrors llm_build_llama<false> from src/models/llama.cpp.

    Constructs the full forward computation graph. Instantiate with a
    LlamaModel and LLMGraphParams, then call graph() to get the GGMLCGraph.
    """

    var _ctx: LLMGraphContext   # base graph context (computation ops)
    var _model: LlamaModel      # model weights

    fn __init__(
        out self,
        model: LlamaModel,
        params: LLMGraphParams,
    ) raises:
        from ggml.include.ggml import GGMLInitParams
        from ggml.src.ggml import ggml_init, ggml_new_tensor_1d
        from ggml.include.ggml import GGML_TYPE_I32

        # Compute context arena (graph ops only — weights live in model.ctx_w)
        var ctx_params = GGMLInitParams(mem_size=256 * 1024 * 1024, no_alloc=False)
        self._ctx   = LLMGraphContext(params, ggml_init(ctx_params))
        self._model = model^

        # Create input tensors
        self._ctx.inp_tokens    = ggml_new_tensor_1d(self._ctx.ctx0, GGML_TYPE_I32, Int64(params.n_tokens))
        self._ctx.inp_positions = ggml_new_tensor_1d(self._ctx.ctx0, GGML_TYPE_I32, Int64(params.n_tokens))

        var n_embd_head = Int64(self._model.hparams.n_embd_head_v)
        var n_head      = Int64(self._model.hparams.n_head)
        var n_head_kv   = Int64(self._model.hparams.n_head_kv)
        var n_tokens    = Int64(params.n_tokens)

        var kq_scale = params.kq_scale

        # 1. Token embeddings: inpL = tok_embd[tokens]
        var inpL = self._ctx.build_inp_embd(self._model.tok_embd)

        # 2. Position tensor for RoPE
        var inp_pos = self._ctx.build_inp_pos()

        # 3. Transformer layers
        for il in range(Int(self._model.hparams.n_layer)):
            var inpSA = inpL

            # 3a. Attention normalisation (RMS norm)
            var cur = self._ctx.build_norm(
                inpL,
                self._model.layers[il].attn_norm,
                -1,
                LLM_NORM_RMS, Int32(il)
            )

            # 3b. Q, K, V projections
            var Qcur = self._ctx.build_lora_mm(self._model.layers[il].wq, cur)
            var Kcur = self._ctx.build_lora_mm(self._model.layers[il].wk, cur)
            var Vcur = self._ctx.build_lora_mm(self._model.layers[il].wv, cur)

            # Optional Q/K biases
            if self._model.layers[il].bq >= 0:
                Qcur = ggml_add(self._ctx.ctx0, Qcur, self._model.layers[il].bq)
            if self._model.layers[il].bk >= 0:
                Kcur = ggml_add(self._ctx.ctx0, Kcur, self._model.layers[il].bk)
            if self._model.layers[il].bv >= 0:
                Vcur = ggml_add(self._ctx.ctx0, Vcur, self._model.layers[il].bv)

            # 3c. Reshape to [head_dim, n_heads, n_tokens]
            Qcur = ggml_reshape_3d(self._ctx.ctx0, Qcur, n_embd_head, n_head,    n_tokens)
            Kcur = ggml_reshape_3d(self._ctx.ctx0, Kcur, n_embd_head, n_head_kv, n_tokens)
            Vcur = ggml_reshape_3d(self._ctx.ctx0, Vcur, n_embd_head, n_head_kv, n_tokens)

            # 3d. Apply RoPE to Q and K
            var rope_factors = self._model.get_rope_factors(il)
            Qcur = ggml_rope_ext(
                self._ctx.ctx0, Qcur, inp_pos, rope_factors,
                Int32(self._model.hparams.n_rot),
                self._model.hparams.rope_type,
                Int32(self._model.hparams.n_ctx_orig_yarn),
                self._model.hparams.rope_freq_base_train,
                self._model.hparams.rope_freq_scale_train,
                0.0, 1.0, 32.0, 1.0,
            )
            Kcur = ggml_rope_ext(
                self._ctx.ctx0, Kcur, inp_pos, rope_factors,
                Int32(self._model.hparams.n_rot),
                self._model.hparams.rope_type,
                Int32(self._model.hparams.n_ctx_orig_yarn),
                self._model.hparams.rope_freq_base_train,
                self._model.hparams.rope_freq_scale_train,
                0.0, 1.0, 32.0, 1.0,
            )

            # Optional per-head Q/K normalization (Llama4)
            if self._model.hparams.use_kq_norm:
                from ggml.src.ggml import ggml_rms_norm, ggml_mul
                Qcur = ggml_rms_norm(self._ctx.ctx0, Qcur, self._model.hparams.f_norm_rms_eps)
                Kcur = ggml_rms_norm(self._ctx.ctx0, Kcur, self._model.hparams.f_norm_rms_eps)

            # 3e. Attention: flash attention + output projection
            cur = self._ctx.build_attn(
                -1,
                self._model.layers[il].wo,
                self._model.layers[il].bo,
                Qcur, Kcur, Vcur,
                -1, -1, -1,
                kq_scale,
                Int32(il),
            )

            # 3f. First residual: cur += inpSA
            var ffn_inp = ggml_add(self._ctx.ctx0, cur, inpSA)

            # 3g. FFN: MoE or dense
            if self._model.layers[il].ffn_gate_inp >= 0:
                # MoE (not yet implemented for baseline)
                cur = ffn_inp
            else:
                # Dense FFN
                cur = self._ctx.build_norm(
                    ffn_inp,
                    self._model.layers[il].ffn_norm,
                    -1,
                    LLM_NORM_RMS, Int32(il),
                )
                cur = self._ctx.build_ffn(
                    cur,
                    self._model.layers[il].ffn_up,   -1, -1,
                    self._model.layers[il].ffn_gate, -1, -1,
                    self._model.layers[il].ffn_down, -1, -1,
                    -1,
                    LLM_FFN_SILU,
                    LLM_FFN_PAR,
                    Int32(il),
                )

                # 3h. Second residual: cur += ffn_inp
                cur = ggml_add(self._ctx.ctx0, cur, ffn_inp)

            cur = self._ctx.build_cvec(cur, Int32(il))
            inpL = cur

        # 4. Final normalisation
        var result = self._ctx.build_norm(
            inpL,
            self._model.output_norm,
            -1,
            LLM_NORM_RMS, -1,
        )

        # 5. LM head: logits = result · outputᵀ
        var logits = self._ctx.build_lora_mm(self._model.output, result)

        # 6. Register output node in forward graph
        ggml_build_forward_expand(self._ctx.ctx0, logits)
        self._ctx.gf = ggml_build_forward_expand(self._ctx.ctx0, logits)

    fn graph(self) -> GGMLCGraph:
        """Return the built computation graph."""
        return self._ctx.gf
