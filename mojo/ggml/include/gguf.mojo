"""
GGUF file format — Mojo port of ggml/include/gguf.h

GGUF binary file structure:
  1. Magic bytes "GGUF" (4 bytes)
  2. Version (uint32)
  3. n_tensors (int64)
  4. n_kv (int64)
  5. KV pairs (key string + type + value)
  6. Tensor infos (name, ndims, shape, type, offset)
  7. Aligned tensor data blob

Mirrors the public C API declared in gguf.h.
"""

# ---------------------------------------------------------------------------
# gguf_type  (mirrors enum gguf_type)
# ---------------------------------------------------------------------------

alias GGUF_TYPE_UINT8   = 0
alias GGUF_TYPE_INT8    = 1
alias GGUF_TYPE_UINT16  = 2
alias GGUF_TYPE_INT16   = 3
alias GGUF_TYPE_UINT32  = 4
alias GGUF_TYPE_INT32   = 5
alias GGUF_TYPE_FLOAT32 = 6
alias GGUF_TYPE_BOOL    = 7
alias GGUF_TYPE_STRING  = 8
alias GGUF_TYPE_ARRAY   = 9
alias GGUF_TYPE_UINT64  = 10
alias GGUF_TYPE_INT64   = 11
alias GGUF_TYPE_FLOAT64 = 12
alias GGUF_TYPE_COUNT   = 13

alias GGUF_MAGIC             = "GGUF"
alias GGUF_VERSION           = 3
alias GGUF_DEFAULT_ALIGNMENT = 32

alias GGUF_KEY_GENERAL_ALIGNMENT = "general.alignment"

# ---------------------------------------------------------------------------
# GGUFKVValue  — union-style storage for a single KV value
# ---------------------------------------------------------------------------

struct GGUFKVValue(Copyable, Movable):
    """Holds one KV value from the GGUF header.

    Mojo does not have C unions; we store all potential types and tag with
    `kv_type` to indicate which field is valid.
    """

    var kv_type: Int32
    var val_u8:    UInt8
    var val_i8:    Int8
    var val_u16:   UInt16
    var val_i16:   Int16
    var val_u32:   UInt32
    var val_i32:   Int32
    var val_f32:   Float32
    var val_u64:   UInt64
    var val_i64:   Int64
    var val_f64:   Float64
    var val_bool:  Bool
    var val_str:   String
    # For GGUF_TYPE_ARRAY: list of strings (most common case in model metadata)
    var val_arr_str:  List[String]
    var val_arr_i32:  List[Int32]
    var val_arr_f32:  List[Float32]
    var arr_type:  Int32   # element type if kv_type == GGUF_TYPE_ARRAY

    fn __init__(out self):
        self.kv_type     = GGUF_TYPE_UINT8
        self.val_u8      = 0
        self.val_i8      = 0
        self.val_u16     = 0
        self.val_i16     = 0
        self.val_u32     = 0
        self.val_i32     = 0
        self.val_f32     = 0.0
        self.val_u64     = 0
        self.val_i64     = 0
        self.val_f64     = 0.0
        self.val_bool    = False
        self.val_str     = ""
        self.val_arr_str = List[String]()
        self.val_arr_i32 = List[Int32]()
        self.val_arr_f32 = List[Float32]()
        self.arr_type    = GGUF_TYPE_UINT8


# ---------------------------------------------------------------------------
# GGUFKVPair
# ---------------------------------------------------------------------------

struct GGUFKVPair(Copyable, Movable):
    """One key-value metadata entry from a GGUF file."""

    var key:   String
    var value: GGUFKVValue

    fn __init__(out self, key: String):
        self.key   = key
        self.value = GGUFKVValue()


# ---------------------------------------------------------------------------
# GGUFTensorInfo  (mirrors gguf tensor info in the file header)
# ---------------------------------------------------------------------------

struct GGUFTensorInfo(Copyable, Movable):
    """Metadata for one tensor stored in a GGUF file."""

    var name:   String
    var n_dims: UInt32
    var ne:     InlineArray[Int64, 4]   # shape (up to 4 dims)
    var t_type: Int32                   # ggml_type
    var offset: UInt64                  # byte offset in tensor data blob

    fn __init__(out self):
        self.name   = ""
        self.n_dims = 0
        self.ne     = InlineArray[Int64, 4](0, 0, 0, 0)
        self.t_type = 0
        self.offset = 0

    fn n_elements(self) -> Int64:
        var n: Int64 = 1
        for i in range(Int(self.n_dims)):
            n *= self.ne[i]
        return n


# ---------------------------------------------------------------------------
# GGUFInitParams  (mirrors struct gguf_init_params)
# ---------------------------------------------------------------------------

struct GGUFInitParams(Copyable, Movable):
    """Parameters passed to gguf_init_from_file().

    Mirrors struct gguf_init_params.
    """

    # If True, do not allocate tensor data (metadata only)
    var no_alloc: Bool

    fn __init__(out self, no_alloc: Bool = False):
        self.no_alloc = no_alloc
