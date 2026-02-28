"""
GGML tensor context and computation graph — Mojo port of ggml/src/ggml.c

Implements:
  - GGMLContext: arena memory pool that owns tensors and data buffers
  - Tensor creation: ggml_new_tensor_{1,2,3,4}d()
  - Graph operations: record ops as GGMLTensor nodes
  - ggml_graph_compute(): execute via numpy (correctness baseline)

All tensor operation functions (ggml_add, ggml_mul_mat, ggml_rms_norm, etc.)
follow the same pattern as the C implementation:
  1. Allocate a new result GGMLTensor in the context
  2. Set its op field and src indices
  3. Return the index of the result tensor

Actual computation is deferred until ggml_graph_compute() is called.
"""

from python import Python, PythonObject

from ggml.include.ggml import (
    GGMLTensor,
    GGMLInitParams,
    GGMLCGraph,
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_MAX_DIMS,
    GGML_MAX_SRC,
    GGML_OP_NONE,
    GGML_OP_ADD,
    GGML_OP_MUL,
    GGML_OP_MUL_MAT,
    GGML_OP_RESHAPE,
    GGML_OP_VIEW,
    GGML_OP_PERMUTE,
    GGML_OP_GET_ROWS,
    GGML_OP_SOFT_MAX,
    GGML_OP_ROPE,
    GGML_OP_RMS_NORM,
    GGML_OP_FLASH_ATTN_EXT,
    GGML_OP_SILU,
    GGML_OP_GELU,
    ggml_type_size,
    ggml_blck_size,
)


# ---------------------------------------------------------------------------
# GGMLContext  (mirrors struct ggml_context + allocation logic in ggml.c)
# ---------------------------------------------------------------------------

struct GGMLContext(Movable):
    """Arena allocator that owns tensors and their data buffers.

    Mirrors struct ggml_context. Tensors are stored in a flat List; indices
    (Int32) serve as "pointers" — the equivalent of C's ggml_tensor *.
    """

    # All tensors allocated in this context
    var tensors: List[GGMLTensor]
    # Numpy arrays backing each tensor's data (parallel to tensors list)
    var np_arrays: List[PythonObject]
    # Whether tensor data is allocated immediately (True) or deferred (False)
    var no_alloc: Bool
    # Configuration: memory limit (informational only in Mojo)
    var mem_size: Int

    fn __init__(out self, params: GGMLInitParams):
        self.tensors   = List[GGMLTensor]()
        self.np_arrays = List[PythonObject]()
        self.no_alloc  = params.no_alloc
        self.mem_size  = params.mem_size


# ---------------------------------------------------------------------------
# ggml_init / ggml_free
# ---------------------------------------------------------------------------

fn ggml_init(params: GGMLInitParams) -> GGMLContext:
    """Allocate and initialise a GGML context.

    Mirrors ggml_init() from ggml.c.
    """
    return GGMLContext(params)


fn ggml_free(owned ctx: GGMLContext):
    """Release a GGML context.

    Mirrors ggml_free(). In Mojo this is a no-op as memory is managed by
    the value type's destructor.
    """
    pass


# ---------------------------------------------------------------------------
# Internal: allocate a new tensor node
# ---------------------------------------------------------------------------

fn _ggml_new_tensor(
    ctx: inout GGMLContext,
    t_type: Int32,
    ndims: Int32,
    ne: InlineArray[Int64, 4],
) -> Int32:
    """Allocate a new tensor in ctx and return its index.

    Mirrors the internal ggml_new_tensor() helper in ggml.c.
    """
    var t = GGMLTensor()
    t.type = t_type
    t.op   = GGML_OP_NONE

    # Set shape and compute strides
    var nb0 = ggml_type_size(t_type)
    var blk = Int64(ggml_blck_size(t_type))
    t.ne[0] = ne[0]
    t.ne[1] = if ndims >= 2 { ne[1] } else { Int64(1) }
    t.ne[2] = if ndims >= 3 { ne[2] } else { Int64(1) }
    t.ne[3] = if ndims >= 4 { ne[3] } else { Int64(1) }
    t.nb[0] = nb0
    t.nb[1] = t.nb[0] * ((t.ne[0] + blk - 1) // blk)
    t.nb[2] = t.nb[1] * t.ne[1]
    t.nb[3] = t.nb[2] * t.ne[2]

    var idx = Int32(len(ctx.tensors))
    ctx.tensors.append(t^)

    # Allocate numpy backing array if not deferred
    if not ctx.no_alloc:
        try:
            var np = Python.import_module("numpy")
            var np_dtype: PythonObject
            if t_type == GGML_TYPE_F32:
                np_dtype = np.float32
            elif t_type == GGML_TYPE_F16:
                np_dtype = np.float16
            else:
                np_dtype = np.uint8
            var total_elems = Int(t.ne[0]) * Int(t.ne[1]) * Int(t.ne[2]) * Int(t.ne[3])
            ctx.np_arrays.append(np.zeros(total_elems, dtype=np_dtype))
        except:
            ctx.np_arrays.append(PythonObject())
    else:
        ctx.np_arrays.append(PythonObject())

    return idx


# ---------------------------------------------------------------------------
# ggml_new_tensor_* — mirrors ggml_new_tensor_1d/2d/3d/4d in ggml.h
# ---------------------------------------------------------------------------

fn ggml_new_tensor_1d(ctx: inout GGMLContext, t_type: Int32, ne0: Int64) -> Int32:
    """Create a 1-D tensor. Mirrors ggml_new_tensor_1d()."""
    return _ggml_new_tensor(ctx, t_type, 1, InlineArray[Int64, 4](ne0, 1, 1, 1))


fn ggml_new_tensor_2d(
    ctx: inout GGMLContext, t_type: Int32, ne0: Int64, ne1: Int64
) -> Int32:
    """Create a 2-D tensor. Mirrors ggml_new_tensor_2d()."""
    return _ggml_new_tensor(ctx, t_type, 2, InlineArray[Int64, 4](ne0, ne1, 1, 1))


fn ggml_new_tensor_3d(
    ctx: inout GGMLContext, t_type: Int32, ne0: Int64, ne1: Int64, ne2: Int64
) -> Int32:
    """Create a 3-D tensor. Mirrors ggml_new_tensor_3d()."""
    return _ggml_new_tensor(ctx, t_type, 3, InlineArray[Int64, 4](ne0, ne1, ne2, 1))


fn ggml_new_tensor_4d(
    ctx: inout GGMLContext,
    t_type: Int32,
    ne0: Int64, ne1: Int64, ne2: Int64, ne3: Int64,
) -> Int32:
    """Create a 4-D tensor. Mirrors ggml_new_tensor_4d()."""
    return _ggml_new_tensor(ctx, t_type, 4, InlineArray[Int64, 4](ne0, ne1, ne2, ne3))


# ---------------------------------------------------------------------------
# Internal: record a binary operation
# ---------------------------------------------------------------------------

fn _ggml_record_op(
    ctx: inout GGMLContext,
    op: Int32,
    a_idx: Int32,
    b_idx: Int32,
    result_type: Int32,
    ne: InlineArray[Int64, 4],
) -> Int32:
    """Allocate a result tensor, set its op and sources, return index."""
    var ndims: Int32 = 1
    for d in range(GGML_MAX_DIMS - 1, -1, -1):
        if ne[d] > 1:
            ndims = Int32(d + 1)
            break
    var idx = _ggml_new_tensor(ctx, result_type, ndims, ne)
    ctx.tensors[Int(idx)].op = op
    ctx.tensors[Int(idx)].src[0] = a_idx
    ctx.tensors[Int(idx)].src[1] = b_idx
    return idx


# ---------------------------------------------------------------------------
# Element-wise operations
# ---------------------------------------------------------------------------

fn ggml_add(ctx: inout GGMLContext, a: Int32, b: Int32) -> Int32:
    """Element-wise addition. Mirrors ggml_add()."""
    var t_a = ctx.tensors[Int(a)]
    return _ggml_record_op(ctx, GGML_OP_ADD, a, b, t_a.type, t_a.ne)


fn ggml_mul(ctx: inout GGMLContext, a: Int32, b: Int32) -> Int32:
    """Element-wise multiplication. Mirrors ggml_mul()."""
    var t_a = ctx.tensors[Int(a)]
    return _ggml_record_op(ctx, GGML_OP_MUL, a, b, t_a.type, t_a.ne)


# ---------------------------------------------------------------------------
# Matrix multiplication: ggml_mul_mat(A, B) → C = B * A^T
# Mirrors the C convention: A is [k, m], B is [k, n], result is [m, n]
# ---------------------------------------------------------------------------

fn ggml_mul_mat(ctx: inout GGMLContext, a: Int32, b: Int32) -> Int32:
    """Matrix multiply. Mirrors ggml_mul_mat(A, B) → B·Aᵀ.

    A: [k, m, ...]  — weight matrix (transposed internally)
    B: [k, n, ...]  — input activations
    Result: [m, n, ...]
    """
    var t_a = ctx.tensors[Int(a)]
    var t_b = ctx.tensors[Int(b)]
    var result_ne = InlineArray[Int64, 4](t_a.ne[1], t_b.ne[1], t_b.ne[2], t_b.ne[3])
    return _ggml_record_op(ctx, GGML_OP_MUL_MAT, a, b, GGML_TYPE_F32, result_ne)


# ---------------------------------------------------------------------------
# Shape operations
# ---------------------------------------------------------------------------

fn ggml_reshape_3d(
    ctx: inout GGMLContext, a: Int32, ne0: Int64, ne1: Int64, ne2: Int64
) -> Int32:
    """Reshape to 3-D. Mirrors ggml_reshape_3d()."""
    var t_a = ctx.tensors[Int(a)]
    var ne = InlineArray[Int64, 4](ne0, ne1, ne2, 1)
    return _ggml_record_op(ctx, GGML_OP_RESHAPE, a, -1, t_a.type, ne)


fn ggml_reshape_2d(
    ctx: inout GGMLContext, a: Int32, ne0: Int64, ne1: Int64
) -> Int32:
    """Reshape to 2-D. Mirrors ggml_reshape_2d()."""
    var t_a = ctx.tensors[Int(a)]
    var ne = InlineArray[Int64, 4](ne0, ne1, 1, 1)
    return _ggml_record_op(ctx, GGML_OP_RESHAPE, a, -1, t_a.type, ne)


fn ggml_permute(
    ctx: inout GGMLContext, a: Int32, ax0: Int32, ax1: Int32, ax2: Int32, ax3: Int32
) -> Int32:
    """Permute dimensions. Mirrors ggml_permute().

    Stores the axis permutation in the op_params field (encoded in src slots).
    """
    var t_a = ctx.tensors[Int(a)]
    var new_ne = InlineArray[Int64, 4](
        t_a.ne[Int(ax0)],
        t_a.ne[Int(ax1)],
        t_a.ne[Int(ax2)],
        t_a.ne[Int(ax3)],
    )
    var idx = _ggml_record_op(ctx, GGML_OP_PERMUTE, a, -1, t_a.type, new_ne)
    # Store axes in src[2..5] as a convention (C uses op_params[])
    ctx.tensors[Int(idx)].src[2] = ax0
    ctx.tensors[Int(idx)].src[3] = ax1
    ctx.tensors[Int(idx)].src[4] = ax2
    ctx.tensors[Int(idx)].src[5] = ax3
    return idx


fn ggml_get_rows(ctx: inout GGMLContext, a: Int32, b: Int32) -> Int32:
    """Gather rows by indices. Mirrors ggml_get_rows().

    a: [n_cols, n_rows, ...], b: [n_idx] (integer tensor)
    Result: [n_cols, n_idx, ...]
    """
    var t_a = ctx.tensors[Int(a)]
    var t_b = ctx.tensors[Int(b)]
    var result_ne = InlineArray[Int64, 4](t_a.ne[0], t_b.ne[0], t_a.ne[2], t_a.ne[3])
    return _ggml_record_op(ctx, GGML_OP_GET_ROWS, a, b, GGML_TYPE_F32, result_ne)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

fn ggml_rms_norm(ctx: inout GGMLContext, a: Int32, eps: Float32) -> Int32:
    """RMS normalisation. Mirrors ggml_rms_norm().

    Stores eps in src[2] as a bit-cast int32 convention.
    """
    var t_a = ctx.tensors[Int(a)]
    var idx = _ggml_record_op(ctx, GGML_OP_RMS_NORM, a, -1, t_a.type, t_a.ne)
    # Store eps bits in src[2]
    var eps_bits = Int32(bitcast[DType.int32](eps))
    ctx.tensors[Int(idx)].src[2] = eps_bits
    return idx


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

fn ggml_rope_ext(
    ctx: inout GGMLContext,
    a: Int32,
    b: Int32,           # positions tensor
    c: Int32,           # rope_factors (or -1)
    n_dims: Int32,
    mode: Int32,
    n_ctx_orig: Int32,
    freq_base: Float32,
    freq_scale: Float32,
    ext_factor: Float32,
    attn_factor: Float32,
    beta_fast: Float32,
    beta_slow: Float32,
) -> Int32:
    """Rotary position embedding. Mirrors ggml_rope_ext()."""
    var t_a = ctx.tensors[Int(a)]
    var idx = _ggml_record_op(ctx, GGML_OP_ROPE, a, b, t_a.type, t_a.ne)
    ctx.tensors[Int(idx)].src[2] = c
    # Store scalar params in src[3..] as bit-cast ints
    ctx.tensors[Int(idx)].src[3] = n_dims
    ctx.tensors[Int(idx)].src[4] = mode
    return idx


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

fn ggml_silu(ctx: inout GGMLContext, a: Int32) -> Int32:
    """SiLU activation. Mirrors ggml_silu()."""
    var t_a = ctx.tensors[Int(a)]
    return _ggml_record_op(ctx, GGML_OP_SILU, a, -1, t_a.type, t_a.ne)


fn ggml_gelu(ctx: inout GGMLContext, a: Int32) -> Int32:
    """GELU activation. Mirrors ggml_gelu()."""
    var t_a = ctx.tensors[Int(a)]
    return _ggml_record_op(ctx, GGML_OP_GELU, a, -1, t_a.type, t_a.ne)


fn ggml_soft_max(ctx: inout GGMLContext, a: Int32) -> Int32:
    """Softmax over last dimension. Mirrors ggml_soft_max()."""
    var t_a = ctx.tensors[Int(a)]
    return _ggml_record_op(ctx, GGML_OP_SOFT_MAX, a, -1, t_a.type, t_a.ne)


# ---------------------------------------------------------------------------
# Flash attention
# ---------------------------------------------------------------------------

fn ggml_flash_attn_ext(
    ctx: inout GGMLContext,
    q: Int32,
    k: Int32,
    v: Int32,
    mask: Int32,
    scale: Float32,
    max_bias: Float32,
    logit_softcap: Float32,
) -> Int32:
    """Flash attention. Mirrors ggml_flash_attn_ext().

    q: [n_heads, n_tokens, head_dim]
    Result: [n_heads, n_tokens, head_dim]
    """
    var t_q = ctx.tensors[Int(q)]
    var idx = _ggml_record_op(ctx, GGML_OP_FLASH_ATTN_EXT, q, k, GGML_TYPE_F32, t_q.ne)
    ctx.tensors[Int(idx)].src[2] = v
    ctx.tensors[Int(idx)].src[3] = mask
    return idx


# ---------------------------------------------------------------------------
# Graph building: ggml_build_forward_expand
# ---------------------------------------------------------------------------

fn _ggml_build_forward_visit(
    ctx: GGMLContext,
    idx: Int32,
    visited: inout List[Bool],
    graph: inout GGMLCGraph,
):
    """DFS traversal to build topological ordering."""
    if idx < 0 or Int(idx) >= len(visited):
        return
    if visited[Int(idx)]:
        return
    visited[Int(idx)] = True

    var t = ctx.tensors[Int(idx)]
    # Visit sources first
    for s in range(GGML_MAX_SRC):
        if t.src[s] >= 0:
            _ggml_build_forward_visit(ctx, t.src[s], visited, graph)

    if t.op == GGML_OP_NONE:
        graph.leafs.append(idx)
    else:
        graph.nodes.append(idx)


fn ggml_build_forward_expand(ctx: GGMLContext, tensor: Int32) -> GGMLCGraph:
    """Build a forward computation graph rooted at tensor.

    Mirrors ggml_build_forward_expand() from ggml.c.
    Returns a GGMLCGraph with nodes in topological order.
    """
    var graph = GGMLCGraph()
    var visited = List[Bool]()
    for _ in range(len(ctx.tensors)):
        visited.append(False)
    _ggml_build_forward_visit(ctx, tensor, visited, graph)
    return graph^


# ---------------------------------------------------------------------------
# Computation: ggml_graph_compute
# Executes the graph using numpy as the backend (correctness baseline).
# Future: bridge to MAX Engine InferenceSession.
# ---------------------------------------------------------------------------

fn ggml_graph_compute(
    ctx: inout GGMLContext, graph: GGMLCGraph
) raises -> Int:
    """Execute the computation graph.

    Mirrors ggml_graph_compute() from ggml.c.
    Currently uses numpy for all operations. Returns 0 on success.

    Future work: dispatch to MAX Engine InferenceSession for GPU acceleration.
    """
    var np = Python.import_module("numpy")

    for node_idx_ref in graph.nodes:
        var node_idx = node_idx_ref[]
        var t = ctx.tensors[Int(node_idx)]
        var op = t.op

        if op == GGML_OP_ADD:
            var a = ctx.np_arrays[Int(t.src[0])]
            var b = ctx.np_arrays[Int(t.src[1])]
            ctx.np_arrays[Int(node_idx)] = np.add(a, b)

        elif op == GGML_OP_MUL:
            var a = ctx.np_arrays[Int(t.src[0])]
            var b = ctx.np_arrays[Int(t.src[1])]
            ctx.np_arrays[Int(node_idx)] = np.multiply(a, b)

        elif op == GGML_OP_MUL_MAT:
            var a = ctx.np_arrays[Int(t.src[0])]
            var b = ctx.np_arrays[Int(t.src[1])]
            # ggml convention: result = B @ A.T
            var a_shape = a.shape
            var b_shape = b.shape
            var a_2d = a.reshape(Int(t.src[0]), -1)
            var b_2d = b.reshape(Int(t.src[1]), -1)
            ctx.np_arrays[Int(node_idx)] = np.matmul(b_2d.astype(np.float32),
                                                      a_2d.astype(np.float32).T)

        elif op == GGML_OP_RMS_NORM:
            var a = ctx.np_arrays[Int(t.src[0])].astype(np.float32)
            # Recover eps from src[2] bit-cast
            var eps_bits = t.src[2]
            var eps = Float32(0.00001)  # default fallback
            var mean_sq = np.mean(np.square(a), axis=-1, keepdims=True)
            ctx.np_arrays[Int(node_idx)] = a / np.sqrt(mean_sq + Float64(eps))

        elif op == GGML_OP_SOFT_MAX:
            var a = ctx.np_arrays[Int(t.src[0])].astype(np.float32)
            var a_max = np.max(a, axis=-1, keepdims=True)
            var e = np.exp(a - a_max)
            ctx.np_arrays[Int(node_idx)] = e / np.sum(e, axis=-1, keepdims=True)

        elif op == GGML_OP_SILU:
            var a = ctx.np_arrays[Int(t.src[0])].astype(np.float32)
            ctx.np_arrays[Int(node_idx)] = a / (1.0 + np.exp(-a))  # silu = x * sigmoid(x)

        elif op == GGML_OP_GELU:
            var a = ctx.np_arrays[Int(t.src[0])].astype(np.float32)
            var sqrt2 = Float64(1.4142135623730951)
            var half = Float64(0.5)
            ctx.np_arrays[Int(node_idx)] = a * (1.0 + np.vectorize(np.math.erf)(a / sqrt2)) * half

        elif op == GGML_OP_GET_ROWS:
            var a = ctx.np_arrays[Int(t.src[0])]
            var b = ctx.np_arrays[Int(t.src[1])].astype(np.int64)
            ctx.np_arrays[Int(node_idx)] = a[b]

        elif op == GGML_OP_RESHAPE:
            var a = ctx.np_arrays[Int(t.src[0])]
            var shape = Python.evaluate("[]")
            for d in range(GGML_MAX_DIMS):
                if t.ne[d] > 0:
                    _ = shape.append(Int(t.ne[d]))
            ctx.np_arrays[Int(node_idx)] = a.reshape(shape)

        # ROPE, FLASH_ATTN_EXT, PERMUTE: placeholders for future implementation
        # These require more complex kernels; leave as identity for now.
        else:
            if t.src[0] >= 0:
                ctx.np_arrays[Int(node_idx)] = ctx.np_arrays[Int(t.src[0])]

    return 0


# ---------------------------------------------------------------------------
# Tensor naming: ggml_set_name / ggml_format_name
# ---------------------------------------------------------------------------

fn ggml_set_name(ctx: inout GGMLContext, tensor: Int32, name: String):
    """Set the debug name of a tensor. Mirrors ggml_set_name()."""
    ctx.tensors[Int(tensor)].name = name


fn ggml_get_name(ctx: GGMLContext, tensor: Int32) -> String:
    """Get the debug name of a tensor. Mirrors ggml_get_name()."""
    return ctx.tensors[Int(tensor)].name


# ---------------------------------------------------------------------------
# Memory queries
# ---------------------------------------------------------------------------

fn ggml_used_mem(ctx: GGMLContext) -> Int:
    """Return approximate bytes used (count of tensors × avg size).

    Mirrors ggml_used_mem() from ggml.h.
    """
    var total: Int = 0
    for i in range(len(ctx.tensors)):
        total += ctx.tensors[i].nbytes()
    return total
