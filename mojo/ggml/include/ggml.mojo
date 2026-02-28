"""
GGML tensor library — Mojo port of ggml/include/ggml.h

Mirrors the public C API of ggml, replacing C types with Mojo equivalents:
  - ggml_type enum   → alias constants GGML_TYPE_*
  - struct ggml_tensor → struct GGMLTensor
  - struct ggml_context → struct GGMLContext
  - struct ggml_cgraph  → struct GGMLCGraph
  - struct ggml_init_params → struct GGMLInitParams

All ggml_* functions are declared here as forward declarations; implementations
live in ggml/src/ggml.mojo.
"""

# ---------------------------------------------------------------------------
# ggml_type  (mirrors enum ggml_type in ggml.h)
# ---------------------------------------------------------------------------

alias GGML_TYPE_F32     = 0
alias GGML_TYPE_F16     = 1
alias GGML_TYPE_Q4_0    = 2
alias GGML_TYPE_Q4_1    = 3
# 4, 5 unused (removed)
alias GGML_TYPE_Q5_0    = 6
alias GGML_TYPE_Q5_1    = 7
alias GGML_TYPE_Q8_0    = 8
alias GGML_TYPE_Q8_1    = 9
alias GGML_TYPE_Q2_K    = 10
alias GGML_TYPE_Q3_K    = 11
alias GGML_TYPE_Q4_K    = 12
alias GGML_TYPE_Q5_K    = 13
alias GGML_TYPE_Q6_K    = 14
alias GGML_TYPE_Q8_K    = 15
alias GGML_TYPE_IQ2_XXS = 16
alias GGML_TYPE_IQ2_XS  = 17
alias GGML_TYPE_IQ3_XXS = 18
alias GGML_TYPE_IQ1_S   = 19
alias GGML_TYPE_IQ4_NL  = 20
alias GGML_TYPE_IQ3_S   = 21
alias GGML_TYPE_IQ2_S   = 22
alias GGML_TYPE_IQ4_XS  = 23
alias GGML_TYPE_I8      = 24
alias GGML_TYPE_I16     = 25
alias GGML_TYPE_I32     = 26
alias GGML_TYPE_I64     = 27
alias GGML_TYPE_F64     = 28
alias GGML_TYPE_IQ1_M   = 29
alias GGML_TYPE_BF16    = 30
alias GGML_TYPE_Q4_0_4_4 = 31
alias GGML_TYPE_Q4_0_4_8 = 32
alias GGML_TYPE_Q4_0_8_8 = 33
alias GGML_TYPE_TQ1_0   = 34
alias GGML_TYPE_TQ2_0   = 35
alias GGML_TYPE_COUNT   = 36

# ---------------------------------------------------------------------------
# ggml_op  (mirrors enum ggml_op in ggml.h — subset for LLM inference)
# ---------------------------------------------------------------------------

alias GGML_OP_NONE       = 0
alias GGML_OP_DUP        = 1
alias GGML_OP_ADD        = 2
alias GGML_OP_ADD1       = 3
alias GGML_OP_MUL        = 5
alias GGML_OP_DIV        = 6
alias GGML_OP_SQR        = 7
alias GGML_OP_SQRT       = 8
alias GGML_OP_SUM        = 10
alias GGML_OP_MEAN       = 12
alias GGML_OP_REPEAT     = 16
alias GGML_OP_MUL_MAT    = 26
alias GGML_OP_RESHAPE    = 35
alias GGML_OP_VIEW       = 36
alias GGML_OP_PERMUTE    = 37
alias GGML_OP_TRANSPOSE  = 38
alias GGML_OP_GET_ROWS   = 39
alias GGML_OP_DIAG_MASK_INF = 41
alias GGML_OP_SOFT_MAX   = 43
alias GGML_OP_ROPE       = 46
alias GGML_OP_RMS_NORM   = 57
alias GGML_OP_FLASH_ATTN_EXT = 62
alias GGML_OP_SILU       = 73
alias GGML_OP_GELU       = 74
alias GGML_OP_COUNT      = 100

# Maximum number of source tensors per operation (mirrors GGML_MAX_SRC)
alias GGML_MAX_SRC = 10
# Maximum number of tensor dimensions (mirrors GGML_MAX_DIMS)
alias GGML_MAX_DIMS = 4
# Maximum tensor name length
alias GGML_MAX_NAME = 64

# ---------------------------------------------------------------------------
# ggml_tensor  (mirrors struct ggml_tensor in ggml.h)
# ---------------------------------------------------------------------------

struct GGMLTensor(Copyable, Movable):
    """A single tensor node in the computation graph.

    Mirrors struct ggml_tensor. Every operation produces a new GGMLTensor
    that records its op type and source tensors; actual data is computed lazily
    when ggml_graph_compute() is called.
    """

    # Data type (GGML_TYPE_*)
    var type: Int32
    # Number of elements in each dimension [ne0, ne1, ne2, ne3]
    var ne: InlineArray[Int64, 4]
    # Stride in bytes for each dimension [nb0, nb1, nb2, nb3]
    var nb: InlineArray[Int64, 4]
    # Operation that produced this tensor (GGML_OP_*)
    var op: Int32
    # Indices into the owning GGMLContext's tensor list for source operands
    # (-1 = no source)
    var src: InlineArray[Int32, 10]   # GGML_MAX_SRC = 10
    # Raw data pointer (owned by the GGMLContext memory buffer)
    var data: UnsafePointer[UInt8]
    # Human-readable name (for debugging / graph tracing)
    var name: String
    # Gradient tensor index (-1 = no gradient)
    var grad: Int32

    fn __init__(out self):
        self.type = GGML_TYPE_F32
        self.ne = InlineArray[Int64, 4](0, 0, 0, 0)
        self.nb = InlineArray[Int64, 4](0, 0, 0, 0)
        self.op = GGML_OP_NONE
        self.src = InlineArray[Int32, 10](-1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
        self.data = UnsafePointer[UInt8]()
        self.name = ""
        self.grad = -1

    fn n_elements(self) -> Int64:
        """Total number of elements (product of all non-zero dimensions)."""
        var n: Int64 = 1
        for i in range(GGML_MAX_DIMS):
            if self.ne[i] > 0:
                n *= self.ne[i]
        return n

    fn nbytes(self) -> Int:
        """Total byte size of the tensor data."""
        # nb[GGML_MAX_DIMS - 1] * ne[GGML_MAX_DIMS - 1]
        return Int(self.nb[GGML_MAX_DIMS - 1]) * Int(self.ne[GGML_MAX_DIMS - 1])

    fn is_contiguous(self) -> Bool:
        """Returns True if the tensor data is laid out contiguously in memory."""
        return self.nb[0] == ggml_type_size(self.type)


# ---------------------------------------------------------------------------
# ggml_init_params  (mirrors struct ggml_init_params)
# ---------------------------------------------------------------------------

struct GGMLInitParams(Copyable, Movable):
    """Parameters for ggml_init().

    Mirrors struct ggml_init_params.
    """

    # Size of the memory buffer in bytes
    var mem_size: Int
    # If True, tensors are not immediately allocated (deferred allocation)
    var no_alloc: Bool

    fn __init__(out self, mem_size: Int = 256 * 1024 * 1024, no_alloc: Bool = False):
        self.mem_size = mem_size
        self.no_alloc = no_alloc


# ---------------------------------------------------------------------------
# ggml_cgraph  (mirrors struct ggml_cgraph)
# ---------------------------------------------------------------------------

struct GGMLCGraph(Movable):
    """Computation graph — a DAG of GGMLTensor nodes.

    Mirrors struct ggml_cgraph. Built by calling ggml_build_forward_expand(),
    then executed by ggml_graph_compute().
    """

    # Indices of non-leaf (operation) tensors in topological order
    var nodes: List[Int32]
    # Indices of leaf (constant / weight) tensors
    var leafs: List[Int32]

    fn __init__(out self):
        self.nodes = List[Int32]()
        self.leafs = List[Int32]()


# ---------------------------------------------------------------------------
# Helper: ggml_type_size  (mirrors ggml_type_size() in ggml.h)
# ---------------------------------------------------------------------------

fn ggml_type_size(t: Int32) -> Int64:
    """Return the size in bytes of a single element of ggml_type t.

    Mirrors ggml_type_size() from ggml.h.
    Only covers element-wise types; quantized block types return the block size.
    """
    if t == GGML_TYPE_F32:  return 4
    if t == GGML_TYPE_F16:  return 2
    if t == GGML_TYPE_BF16: return 2
    if t == GGML_TYPE_I8:   return 1
    if t == GGML_TYPE_I16:  return 2
    if t == GGML_TYPE_I32:  return 4
    if t == GGML_TYPE_I64:  return 8
    if t == GGML_TYPE_F64:  return 8
    # Quantized block sizes (bytes per block)
    if t == GGML_TYPE_Q4_0: return 18   # (sizeof(float16) + 16 * 4-bit pairs) = 2 + 16 = 18
    if t == GGML_TYPE_Q4_1: return 20
    if t == GGML_TYPE_Q5_0: return 22
    if t == GGML_TYPE_Q5_1: return 24
    if t == GGML_TYPE_Q8_0: return 34
    if t == GGML_TYPE_Q2_K: return 84
    if t == GGML_TYPE_Q3_K: return 110
    if t == GGML_TYPE_Q4_K: return 144
    if t == GGML_TYPE_Q5_K: return 176
    if t == GGML_TYPE_Q6_K: return 210
    return 0


fn ggml_blck_size(t: Int32) -> Int32:
    """Return the number of elements per quantization block.

    Mirrors ggml_blck_size() from ggml.h.
    Returns 1 for non-quantized types.
    """
    if t == GGML_TYPE_Q4_0: return 32
    if t == GGML_TYPE_Q4_1: return 32
    if t == GGML_TYPE_Q5_0: return 32
    if t == GGML_TYPE_Q5_1: return 32
    if t == GGML_TYPE_Q8_0: return 32
    if t == GGML_TYPE_Q2_K: return 256
    if t == GGML_TYPE_Q3_K: return 256
    if t == GGML_TYPE_Q4_K: return 256
    if t == GGML_TYPE_Q5_K: return 256
    if t == GGML_TYPE_Q6_K: return 256
    return 1
