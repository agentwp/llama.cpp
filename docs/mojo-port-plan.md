# Mojo Port Plan: llama.cpp → Mojo

## Overview

This document describes the plan for porting llama.cpp from C/C++ to Mojo, preserving the exact file structure, function names, and call graph of the original C++ codebase.

The Mojo port lives in `mojo/` and mirrors `llama.cpp`'s layout:

```
mojo/
├── pixi.toml                    ← build/dependency config
├── main.mojo                    ← mirrors examples/main/main.cpp
├── include/
│   └── llama.mojo               ← mirrors include/llama.h (public API)
├── ggml/
│   ├── include/
│   │   ├── ggml.mojo            ← mirrors ggml/include/ggml.h
│   │   ├── ggml-alloc.mojo
│   │   ├── ggml-backend.mojo
│   │   └── gguf.mojo            ← mirrors ggml/include/gguf.h
│   └── src/
│       ├── ggml.mojo            ← mirrors ggml/src/ggml.c
│       ├── ggml-alloc.mojo
│       ├── ggml-quants.mojo     ← mirrors ggml/src/ggml-quants.c
│       └── gguf.mojo            ← mirrors ggml/src/gguf.cpp
└── src/
    ├── llama.mojo               ← mirrors src/llama.cpp
    ├── llama-arch.mojo          ← mirrors src/llama-arch.h/cpp
    ├── llama-batch.mojo         ← mirrors src/llama-batch.h/cpp
    ├── llama-context.mojo       ← mirrors src/llama-context.h/cpp
    ├── llama-cparams.mojo       ← mirrors src/llama-cparams.h/cpp
    ├── llama-graph.mojo         ← mirrors src/llama-graph.h/cpp
    ├── llama-hparams.mojo       ← mirrors src/llama-hparams.h/cpp
    ├── llama-impl.mojo          ← mirrors src/llama-impl.h/cpp
    ├── llama-kv-cache.mojo      ← mirrors src/llama-kv-cache.h/cpp
    ├── llama-model.mojo         ← mirrors src/llama-model.h/cpp
    ├── llama-model-loader.mojo  ← mirrors src/llama-model-loader.h/cpp
    ├── llama-mmap.mojo          ← mirrors src/llama-mmap.h/cpp
    ├── llama-quant.mojo         ← mirrors src/llama-quant.cpp
    ├── llama-sampler.mojo       ← mirrors src/llama-sampler.h/cpp
    ├── llama-vocab.mojo         ← mirrors src/llama-vocab.h/cpp
    ├── unicode.mojo             ← mirrors src/unicode.h/cpp
    └── models/
        └── llama.mojo           ← mirrors src/models/llama.cpp
```

## Design Principles

1. **Function-by-function fidelity**: Every C function maps to a Mojo function with the same name and semantics
2. **Type-by-type fidelity**: Every C struct maps to a Mojo struct with the same fields
3. **MAX Engine execution**: `ggml_graph_compute` bridges to MAX Engine (or numpy) for actual tensor math
4. **Native Mojo types**: Use Mojo's `UnsafePointer`, `InlineArray`, `List`, `Dict` instead of C stdlib equivalents
5. **No PyTorch dependency**: Unlike the m-vllm project, this port uses numpy (via Python interop) for initial correctness, and will migrate to MAX Engine native ops

## Component Mapping

### ggml Layer (Tensor Foundation)

| C/C++ | Mojo | Notes |
|-------|------|-------|
| `ggml_type` enum | `alias GGML_TYPE_*` | Integer aliases |
| `struct ggml_tensor` | `struct GGMLTensor` | `UnsafePointer` for data |
| `struct ggml_context` | `struct GGMLContext` | Arena allocator |
| `struct ggml_cgraph` | `struct GGMLCGraph` | List of tensor nodes |
| `ggml_init()` | `fn ggml_init()` | Allocate context |
| `ggml_new_tensor_*()` | `fn ggml_new_tensor_*()` | Allocate in context |
| `ggml_mul_mat()` | `fn ggml_mul_mat()` | Records op in graph |
| `ggml_rope_ext()` | `fn ggml_rope_ext()` | Records RoPE op |
| `ggml_graph_compute()` | `fn ggml_graph_compute()` | Executes via numpy/MAX |

### GGUF Layer (Model File Format)

| C/C++ | Mojo | Notes |
|-------|------|-------|
| `gguf_type` enum | `alias GGUF_TYPE_*` | KV data types |
| `struct gguf_context` | `struct GGUFContext` | File metadata + tensors |
| `gguf_init_from_file()` | `fn gguf_init_from_file()` | Binary file parser |
| `gguf_get_val_*()` | `fn gguf_get_val_*()` | KV accessors |
| `gguf_get_n_tensors()` | `fn gguf_get_n_tensors()` | Tensor count |

### llama API Layer

| C/C++ | Mojo | Notes |
|-------|------|-------|
| `struct llama_hparams` | `struct LlamaHParams` | Model hyperparameters |
| `struct llama_model` | `struct LlamaModel` | Weights container |
| `struct llama_context` | `struct LlamaContext` | Inference state |
| `struct llama_kv_cache` | `struct LlamaKVCache` | KV cache |
| `struct llama_vocab` | `struct LlamaVocab` | Tokenizer |
| `llama_model_load_from_file()` | `fn llama_model_load_from_file()` | Load GGUF |
| `llama_decode()` | `fn llama_decode()` | Run inference |
| `llama_tokenize()` | `fn llama_tokenize()` | Tokenize text |

### Model Architectures

The `src/models/llama.mojo` file mirrors `src/models/llama.cpp`:
- `struct llm_build_llama` with `__init__` constructor that builds the graph
- Calls inherited graph-builder methods: `build_inp_embd`, `build_norm`, `build_attn`, `build_ffn`
- For each layer: attention norm → QKV projection → RoPE → attention → FFN

## Build & Test

### Prerequisites
```bash
cd ~/dev/llama.cpp/mojo
pixi install
```

### Run example
```bash
pixi run run
```

### Run tests
```bash
pixi run test
```

## C++ Baseline (validated 2026-02-28)

Model: Qwen2.5-0.5B-Instruct-GGUF Q4_K_M (469 MB)
Hardware: Apple Silicon (MTLGPUFamilyApple8, MTL+BLAS)
Build: b8182-05728db1

| Test | Result |
|------|--------|
| `ctest` (49 tests) | 47/49 passed (96%) |
| `test-tokenizers-ggml-vocabs` | FAIL (known edge case) |
| `test-jinja-py` | FAIL (Python jinja dep) |
| Prompt processing (pp512) | **582 t/s** |
| Token generation (tg128) | **96.9 t/s** |
| Interactive inference | "Hello! How can I assist you today?" ✓ |

Model cached at: `~/Library/Caches/llama.cpp/`

## Implementation Status

- [x] Directory structure created
- [x] pixi.toml configured
- [x] `ggml/include/ggml.mojo` — tensor types and public API
- [x] `ggml/include/gguf.mojo` — GGUF type definitions
- [x] `ggml/src/gguf.mojo` — GGUF binary file parser
- [x] `ggml/src/ggml.mojo` — context, graph, ops (numpy execution backend)
- [x] `src/llama-arch.mojo` — architecture enums, KV key strings, tensor name patterns
- [x] `src/llama-hparams.mojo` — hyperparameters struct
- [x] `src/llama-vocab.mojo` — tokenizer (BPE/SPM, encode/decode)
- [x] `src/llama-model.mojo` — LlamaModel and LlamaLayer weight structs
- [x] `src/llama-model-loader.mojo` — GGUF loading and weight dequantization
- [x] `src/llama-kv-cache.mojo` — KV cache with numpy backing arrays
- [x] `src/llama-context.mojo` — inference context (llama_decode, logit access)
- [x] `src/llama-graph.mojo` — LLMGraphContext base class with build_* methods
- [x] `src/llama-sampler.mojo` — token sampling (greedy, top-k, top-p, temp)
- [x] `src/models/llama.mojo` — LLaMA forward pass (all 32 layers)
- [x] `include/llama.mojo` — public API (mirrors include/llama.h)
- [x] `main.mojo` — example program (mirrors examples/main/main.cpp)
- [x] `tests/test_ggml_ctx.mojo` — GGMLContext and graph-compute tests
- [x] `tests/test_gguf_load.mojo` — GGUF file parser tests
- [x] `tests/test_tokenizer.mojo` — tokenize/detokenize round-trip tests
- [x] `tests/test_kv_cache.mojo` — KV cache slot allocation tests
- [x] `tests/test_inference.mojo` — end-to-end inference smoke test
