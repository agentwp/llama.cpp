"""
GGUF file parser — Mojo port of ggml/src/gguf.cpp

Implements binary parsing of GGUF model files.
Uses Python's `struct` module for reading the binary format
(a thin interop layer until Mojo has native file I/O primitives).

Key public functions (mirrors gguf.h):
  gguf_init_from_file()  — parse file, return GGUFContext
  gguf_free()            — release resources (no-op for Mojo value types)
  gguf_get_version()     — file format version
  gguf_get_alignment()   — alignment value
  gguf_get_data_offset() — byte offset of tensor data blob
  gguf_get_n_kv()        — number of KV metadata pairs
  gguf_find_key()        — search for a key, returns index or -1
  gguf_get_key()         — get key string by index
  gguf_get_kv_type()     — type of KV value at index
  gguf_get_val_*()       — typed getters for KV values
  gguf_get_n_tensors()   — number of tensors
  gguf_get_tensor_name() — tensor name by index
  gguf_get_tensor_type() — tensor ggml_type by index
  gguf_get_tensor_offset() — tensor data offset by index
"""

from python import Python, PythonObject

from ggml.include.gguf import (
    GGUFContext,
    GGUFInitParams,
    GGUFKVPair,
    GGUFKVValue,
    GGUFTensorInfo,
    GGUF_MAGIC,
    GGUF_TYPE_UINT8,
    GGUF_TYPE_INT8,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_INT16,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_UINT64,
    GGUF_TYPE_INT64,
    GGUF_TYPE_FLOAT64,
    GGUF_DEFAULT_ALIGNMENT,
)


# ---------------------------------------------------------------------------
# GGUFContext — mirrors struct gguf_context (internal state)
# ---------------------------------------------------------------------------

struct GGUFContext(Movable):
    """Parsed GGUF file metadata.

    Mirrors struct gguf_context from gguf.cpp.
    """

    var version:     UInt32
    var alignment:   UInt32
    var data_offset: Int64           # byte offset of tensor data in file
    var kv:          List[GGUFKVPair]
    var infos:       List[GGUFTensorInfo]

    fn __init__(out self):
        self.version     = 0
        self.alignment   = GGUF_DEFAULT_ALIGNMENT
        self.data_offset = 0
        self.kv          = List[GGUFKVPair]()
        self.infos       = List[GGUFTensorInfo]()


# ---------------------------------------------------------------------------
# Internal helpers for reading binary data via Python struct module
# ---------------------------------------------------------------------------

fn _read_str(f: PythonObject, struct_m: PythonObject) raises -> String:
    """Read a GGUF string: uint64 length + bytes (no null terminator)."""
    var raw_len = f.read(8)
    var length = Int(struct_m.unpack_from("<Q", raw_len)[0])
    if length == 0:
        return ""
    var raw_bytes = f.read(length)
    return String(raw_bytes.decode("utf-8", errors="replace"))


fn _read_kv_value(
    f: PythonObject,
    struct_m: PythonObject,
    kv_type: Int32,
) raises -> GGUFKVValue:
    """Read a single GGUF KV value of the given type."""
    var val = GGUFKVValue()
    val.kv_type = kv_type

    if kv_type == GGUF_TYPE_UINT8:
        val.val_u8 = UInt8(struct_m.unpack_from("<B", f.read(1))[0])
    elif kv_type == GGUF_TYPE_INT8:
        val.val_i8 = Int8(struct_m.unpack_from("<b", f.read(1))[0])
    elif kv_type == GGUF_TYPE_UINT16:
        val.val_u16 = UInt16(struct_m.unpack_from("<H", f.read(2))[0])
    elif kv_type == GGUF_TYPE_INT16:
        val.val_i16 = Int16(struct_m.unpack_from("<h", f.read(2))[0])
    elif kv_type == GGUF_TYPE_UINT32:
        val.val_u32 = UInt32(struct_m.unpack_from("<I", f.read(4))[0])
    elif kv_type == GGUF_TYPE_INT32:
        val.val_i32 = Int32(struct_m.unpack_from("<i", f.read(4))[0])
    elif kv_type == GGUF_TYPE_FLOAT32:
        val.val_f32 = Float32(struct_m.unpack_from("<f", f.read(4))[0])
    elif kv_type == GGUF_TYPE_BOOL:
        var b = UInt8(struct_m.unpack_from("<B", f.read(1))[0])
        val.val_bool = (b != 0)
    elif kv_type == GGUF_TYPE_STRING:
        val.val_str = _read_str(f, struct_m)
    elif kv_type == GGUF_TYPE_UINT64:
        val.val_u64 = UInt64(struct_m.unpack_from("<Q", f.read(8))[0])
    elif kv_type == GGUF_TYPE_INT64:
        val.val_i64 = Int64(struct_m.unpack_from("<q", f.read(8))[0])
    elif kv_type == GGUF_TYPE_FLOAT64:
        val.val_f64 = Float64(struct_m.unpack_from("<d", f.read(8))[0])
    elif kv_type == GGUF_TYPE_ARRAY:
        # Array: element_type (uint32) + n_elements (uint64) + elements
        var arr_type_raw = struct_m.unpack_from("<I", f.read(4))[0]
        var arr_type = Int32(arr_type_raw)
        var n_elems = Int(struct_m.unpack_from("<Q", f.read(8))[0])
        val.arr_type = arr_type
        for _ in range(n_elems):
            if arr_type == GGUF_TYPE_STRING:
                val.val_arr_str.append(_read_str(f, struct_m))
            elif arr_type == GGUF_TYPE_INT32:
                val.val_arr_i32.append(
                    Int32(struct_m.unpack_from("<i", f.read(4))[0])
                )
            elif arr_type == GGUF_TYPE_UINT32:
                val.val_arr_i32.append(
                    Int32(struct_m.unpack_from("<I", f.read(4))[0])
                )
            elif arr_type == GGUF_TYPE_FLOAT32:
                val.val_arr_f32.append(
                    Float32(struct_m.unpack_from("<f", f.read(4))[0])
                )
            else:
                # Skip unsupported element types: read and discard
                # (handle in a future iteration)
                _ = _skip_gguf_value(f, struct_m, arr_type)

    return val


fn _skip_gguf_value(
    f: PythonObject, struct_m: PythonObject, kv_type: Int32
) raises -> Bool:
    """Skip over a single GGUF value of the given type (reads and discards)."""
    if kv_type == GGUF_TYPE_UINT8 or kv_type == GGUF_TYPE_INT8 or kv_type == GGUF_TYPE_BOOL:
        _ = f.read(1)
    elif kv_type == GGUF_TYPE_UINT16 or kv_type == GGUF_TYPE_INT16:
        _ = f.read(2)
    elif kv_type == GGUF_TYPE_UINT32 or kv_type == GGUF_TYPE_INT32 or kv_type == GGUF_TYPE_FLOAT32:
        _ = f.read(4)
    elif kv_type == GGUF_TYPE_UINT64 or kv_type == GGUF_TYPE_INT64 or kv_type == GGUF_TYPE_FLOAT64:
        _ = f.read(8)
    elif kv_type == GGUF_TYPE_STRING:
        var raw_len = f.read(8)
        var length = Int(struct_m.unpack_from("<Q", raw_len)[0])
        _ = f.read(length)
    return True


# ---------------------------------------------------------------------------
# gguf_init_from_file  (mirrors gguf_init_from_file() in gguf.h)
# ---------------------------------------------------------------------------

fn gguf_init_from_file(fname: String, params: GGUFInitParams) raises -> GGUFContext:
    """Parse a GGUF file and return the metadata context.

    Mirrors gguf_init_from_file() from gguf.h / gguf.cpp.

    Args:
        fname:  Path to the .gguf file.
        params: Init parameters (no_alloc flag).

    Returns:
        GGUFContext with all KV pairs and tensor infos populated.
    """
    var ctx = GGUFContext()
    var struct_m = Python.import_module("struct")
    var builtins = Python.import_module("builtins")
    var f = builtins.open(fname, "rb")

    # 1. Magic
    var magic = f.read(4).decode("ascii")
    if magic != GGUF_MAGIC:
        _ = f.close()
        raise Error("gguf_init_from_file: bad magic '" + magic + "'")

    # 2. Version
    ctx.version = UInt32(struct_m.unpack_from("<I", f.read(4))[0])
    if ctx.version != 3 and ctx.version != 2:
        _ = f.close()
        raise Error("gguf_init_from_file: unsupported version " + String(ctx.version))

    # 3. n_tensors, n_kv
    var n_tensors = Int(struct_m.unpack_from("<q", f.read(8))[0])
    var n_kv      = Int(struct_m.unpack_from("<q", f.read(8))[0])

    # 4. KV pairs
    for _ in range(n_kv):
        var key = _read_str(f, struct_m)
        var kv_type = Int32(struct_m.unpack_from("<I", f.read(4))[0])
        var pair = GGUFKVPair(key)
        pair.value = _read_kv_value(f, struct_m, kv_type)
        ctx.kv.append(pair^)

    # Extract alignment from KV if present
    for i in range(len(ctx.kv)):
        if ctx.kv[i].key == "general.alignment":
            ctx.alignment = UInt32(ctx.kv[i].value.val_u32)
            break

    # 5. Tensor infos
    for _ in range(n_tensors):
        var info = GGUFTensorInfo()
        info.name   = _read_str(f, struct_m)
        info.n_dims = UInt32(struct_m.unpack_from("<I", f.read(4))[0])
        for d in range(Int(info.n_dims)):
            info.ne[d] = Int64(struct_m.unpack_from("<q", f.read(8))[0])
        info.t_type = Int32(struct_m.unpack_from("<I", f.read(4))[0])
        info.offset = UInt64(struct_m.unpack_from("<Q", f.read(8))[0])
        ctx.infos.append(info^)

    # 6. Data offset = current file position aligned to ctx.alignment
    var pos_raw = f.tell()
    var pos = Int(pos_raw)
    var align = Int(ctx.alignment)
    var remainder = pos % align
    if remainder != 0:
        pos += align - remainder
    ctx.data_offset = Int64(pos)

    _ = f.close()
    return ctx^


# ---------------------------------------------------------------------------
# gguf_free  (mirrors gguf_free() — no-op for Mojo value types)
# ---------------------------------------------------------------------------

fn gguf_free(ctx: GGUFContext):
    """Release resources held by a GGUFContext.

    Mirrors gguf_free(). In Mojo, GGUFContext is a value type so this is
    mostly a semantic no-op; the context is freed when it goes out of scope.
    """
    pass


# ---------------------------------------------------------------------------
# Metadata accessors  (mirrors gguf_get_* functions)
# ---------------------------------------------------------------------------

fn gguf_get_version(ctx: GGUFContext) -> UInt32:
    """Return the GGUF file format version."""
    return ctx.version


fn gguf_get_alignment(ctx: GGUFContext) -> Int:
    """Return the tensor data alignment in bytes."""
    return Int(ctx.alignment)


fn gguf_get_data_offset(ctx: GGUFContext) -> Int64:
    """Return the byte offset of the tensor data blob in the file."""
    return ctx.data_offset


fn gguf_get_n_kv(ctx: GGUFContext) -> Int64:
    """Return the number of KV metadata pairs."""
    return Int64(len(ctx.kv))


fn gguf_find_key(ctx: GGUFContext, key: String) -> Int64:
    """Find the index of a KV pair by key name. Returns -1 if not found."""
    for i in range(len(ctx.kv)):
        if ctx.kv[i].key == key:
            return Int64(i)
    return -1


fn gguf_get_key(ctx: GGUFContext, key_id: Int64) -> String:
    """Return the key string at the given index."""
    return ctx.kv[Int(key_id)].key


fn gguf_get_kv_type(ctx: GGUFContext, key_id: Int64) -> Int32:
    """Return the gguf_type of the value at the given index."""
    return ctx.kv[Int(key_id)].value.kv_type


# --- Typed value getters ---

fn gguf_get_val_u8(ctx: GGUFContext, key_id: Int64) -> UInt8:
    return ctx.kv[Int(key_id)].value.val_u8

fn gguf_get_val_i8(ctx: GGUFContext, key_id: Int64) -> Int8:
    return ctx.kv[Int(key_id)].value.val_i8

fn gguf_get_val_u16(ctx: GGUFContext, key_id: Int64) -> UInt16:
    return ctx.kv[Int(key_id)].value.val_u16

fn gguf_get_val_i16(ctx: GGUFContext, key_id: Int64) -> Int16:
    return ctx.kv[Int(key_id)].value.val_i16

fn gguf_get_val_u32(ctx: GGUFContext, key_id: Int64) -> UInt32:
    return ctx.kv[Int(key_id)].value.val_u32

fn gguf_get_val_i32(ctx: GGUFContext, key_id: Int64) -> Int32:
    return ctx.kv[Int(key_id)].value.val_i32

fn gguf_get_val_f32(ctx: GGUFContext, key_id: Int64) -> Float32:
    return ctx.kv[Int(key_id)].value.val_f32

fn gguf_get_val_bool(ctx: GGUFContext, key_id: Int64) -> Bool:
    return ctx.kv[Int(key_id)].value.val_bool

fn gguf_get_val_str(ctx: GGUFContext, key_id: Int64) -> String:
    return ctx.kv[Int(key_id)].value.val_str

fn gguf_get_val_u64(ctx: GGUFContext, key_id: Int64) -> UInt64:
    return ctx.kv[Int(key_id)].value.val_u64

fn gguf_get_val_i64(ctx: GGUFContext, key_id: Int64) -> Int64:
    return ctx.kv[Int(key_id)].value.val_i64

fn gguf_get_val_f64(ctx: GGUFContext, key_id: Int64) -> Float64:
    return ctx.kv[Int(key_id)].value.val_f64


# --- Tensor info accessors ---

fn gguf_get_n_tensors(ctx: GGUFContext) -> Int64:
    """Return the number of tensors described in the file."""
    return Int64(len(ctx.infos))


fn gguf_find_tensor(ctx: GGUFContext, name: String) -> Int64:
    """Find tensor index by name. Returns -1 if not found."""
    for i in range(len(ctx.infos)):
        if ctx.infos[i].name == name:
            return Int64(i)
    return -1


fn gguf_get_tensor_name(ctx: GGUFContext, i: Int64) -> String:
    """Return the name of tensor at index i."""
    return ctx.infos[Int(i)].name


fn gguf_get_tensor_type(ctx: GGUFContext, i: Int64) -> Int32:
    """Return the ggml_type of tensor at index i."""
    return ctx.infos[Int(i)].t_type


fn gguf_get_tensor_offset(ctx: GGUFContext, i: Int64) -> UInt64:
    """Return the data offset of tensor at index i (relative to data_offset)."""
    return ctx.infos[Int(i)].offset
