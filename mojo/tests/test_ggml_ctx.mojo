"""
tests/test_ggml_ctx.mojo — Mojo port of test-ggml-ctx subset

Tests for GGMLContext tensor allocation and basic graph-compute operations.
  - ggml_init / ggml_free lifecycle
  - Tensor creation (1-D, 2-D) and shape queries
  - ggml_add and ggml_mul_mat record correct op codes
  - ggml_build_forward_expand populates cgraph.nodes
  - ggml_graph_compute executes without error (numpy backend)

Run with:
    pixi run mojo test tests/test_ggml_ctx.mojo
"""

from testing import assert_equal, assert_true

from ggml.include.ggml import (
    GGMLInitParams,
    GGMLCGraph,
    GGML_TYPE_F32,
    GGML_OP_ADD,
    GGML_OP_MUL_MAT,
    GGML_OP_NONE,
)
from ggml.src.ggml import (
    ggml_init,
    ggml_free,
    ggml_new_tensor_1d,
    ggml_new_tensor_2d,
    ggml_add,
    ggml_mul_mat,
    ggml_build_forward_expand,
    ggml_graph_compute,
)


fn test_ctx_init_free() raises:
    """ggml_init + ggml_free does not raise."""
    var params = GGMLInitParams()
    params.mem_size = 1024 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    ggml_free(ctx)


fn test_new_tensor_1d_shape() raises:
    """1-D tensor has correct ne[0]."""
    var params = GGMLInitParams()
    params.mem_size = 64 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    var idx = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(128))
    assert_equal(ctx.tensors[idx].ne[0], Int64(128), "ne[0] should be 128")
    assert_equal(ctx.tensors[idx].ne[1], Int64(1),   "ne[1] should be 1")
    ggml_free(ctx)


fn test_new_tensor_2d_shape() raises:
    """2-D tensor has correct ne[0] and ne[1]."""
    var params = GGMLInitParams()
    params.mem_size = 64 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    var idx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(16), Int64(32))
    assert_equal(ctx.tensors[idx].ne[0], Int64(16), "ne[0] should be 16")
    assert_equal(ctx.tensors[idx].ne[1], Int64(32), "ne[1] should be 32")
    ggml_free(ctx)


fn test_ggml_add_records_op() raises:
    """ggml_add creates a tensor with op == GGML_OP_ADD."""
    var params = GGMLInitParams()
    params.mem_size = 64 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    var a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(4))
    var b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(4))
    var c = ggml_add(ctx, a, b)
    assert_equal(ctx.tensors[c].op, GGML_OP_ADD, "op should be GGML_OP_ADD")
    ggml_free(ctx)


fn test_ggml_mul_mat_records_op() raises:
    """ggml_mul_mat creates a tensor with op == GGML_OP_MUL_MAT."""
    var params = GGMLInitParams()
    params.mem_size = 128 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    # a: [4, 8]  b: [4, 3]  → result: [8, 3]
    var a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(4), Int64(8))
    var b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(4), Int64(3))
    var c = ggml_mul_mat(ctx, a, b)
    assert_equal(ctx.tensors[c].op, GGML_OP_MUL_MAT, "op should be GGML_OP_MUL_MAT")
    ggml_free(ctx)


fn test_build_forward_expand_populates_graph() raises:
    """ggml_build_forward_expand adds nodes to cgraph."""
    var params = GGMLInitParams()
    params.mem_size = 64 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    var a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(8))
    var b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(8))
    var c = ggml_add(ctx, a, b)

    var gf = GGMLCGraph()
    ggml_build_forward_expand(ctx, gf, c)
    assert_true(len(gf.nodes) > 0, "graph should have at least one node")
    ggml_free(ctx)


fn test_graph_compute_no_error() raises:
    """ggml_graph_compute returns 0 (success) for a simple add."""
    var params = GGMLInitParams()
    params.mem_size = 64 * 1024
    params.no_alloc = False
    var ctx = ggml_init(params)
    var a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(4))
    var b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(4))
    var c = ggml_add(ctx, a, b)

    var gf = GGMLCGraph()
    ggml_build_forward_expand(ctx, gf, c)
    var ret = ggml_graph_compute(ctx, gf)
    assert_equal(ret, 0, "ggml_graph_compute should return 0")
    ggml_free(ctx)


def main() raises:
    test_ctx_init_free()
    test_new_tensor_1d_shape()
    test_new_tensor_2d_shape()
    test_ggml_add_records_op()
    test_ggml_mul_mat_records_op()
    test_build_forward_expand_populates_graph()
    test_graph_compute_no_error()
    print("test_ggml_ctx: all tests passed")
