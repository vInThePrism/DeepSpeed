# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch
from torch.fx import Graph

from deepspeed.compile.fx import add_end_backward, add_grad_reduce, replace_reduce_outputs_with_none, get_output_node
from deepspeed.compile.util import get_deepcompile_handle, is_deepcompile_supported


@pytest.mark.skipif(not is_deepcompile_supported(), reason="DeepCompile requires CUDA and supported PyTorch")
@pytest.mark.sequential
def test_end_backward_depends_on_all_reduce_nodes():
    get_deepcompile_handle()

    graph = Graph()
    grad = graph.placeholder("grad")
    reduce_a = graph.create_node("call_function", torch.ops.dc.reduce_grad.default, (grad, 7, 11), name="reduce_a")
    reduce_b = graph.create_node("call_function", torch.ops.dc.reduce_grad.default, (grad, 7, 12), name="reduce_b")
    graph.output((grad, ))

    add_end_backward(graph, 7)
    replace_reduce_outputs_with_none(graph)
    graph.lint()

    end_backward = next(n for n in graph.nodes if n.target == torch.ops.dc.end_backward.default)
    deps, graph_id, _ = end_backward.args
    output_node = get_output_node(graph)

    assert graph_id == 7
    assert list(deps) == [reduce_a, reduce_b]
    assert end_backward in reduce_a.users
    assert end_backward in reduce_b.users
    assert output_node.args == ((grad, ), )


def _fake_reduce(grad, graph_id, ds_id):
    return grad


def test_add_grad_reduce_keeps_other_users_on_local_grad():
    # Regression test for #7682: for `y = linear(x) + p` with `p` shaped like `y`, the backward graph
    # returns grad(y) itself as grad(p), and the backward of `linear` reads the same value. Only the
    # output slot of `p` may be routed through the reduce op.
    graph = Graph()
    grad_y = graph.placeholder("grad_y")
    w_grad = graph.call_function(torch.ops.aten.sum.dim_IntList, (grad_y, [0]))
    graph.output((w_grad, grad_y))

    reduce = add_grad_reduce(graph, grad_y, 1, _fake_reduce, extra_args=[0, 5], name="reduce_p")
    graph.lint()

    output_node = get_output_node(graph)
    assert output_node.args == ((w_grad, reduce), )
    assert w_grad.args[0] is grad_y  # the other consumer still reads the local gradient
    # reduce_grad frees its input, so it gets its own copy of the shared gradient
    copy = reduce.args[0]
    assert copy.target == torch.ops.aten.clone.default and copy.args == (grad_y, )
    assert reduce.args[1:] == (0, 5)


def test_add_grad_reduce_uses_the_grad_directly_when_it_has_no_other_users():
    graph = Graph()
    grad = graph.placeholder("grad")
    graph.output((grad, ))

    reduce = add_grad_reduce(graph, grad, 0, _fake_reduce, extra_args=[0, 3], name="reduce_p")
    graph.lint()

    assert reduce.args == (grad, 0, 3)
    assert all(n.target != torch.ops.aten.clone.default for n in graph.nodes)


def test_add_grad_reduce_gives_each_output_slot_its_own_reduce():
    # Two parameters can share one gradient node (e.g. `x + p1 + p2`); each output slot must get
    # its own reduce op so both parameters are reduced.
    graph = Graph()
    grad = graph.placeholder("grad")
    graph.output([grad, grad])

    reduce_1 = add_grad_reduce(graph, grad, 0, _fake_reduce, extra_args=[0, 1], name="reduce_p1")
    reduce_2 = add_grad_reduce(graph, grad, 1, _fake_reduce, extra_args=[0, 2], name="reduce_p2")
    graph.lint()

    assert get_output_node(graph).args == ([reduce_1, reduce_2], )
    # reduce_grad frees its input, so neither reduce may consume the shared gradient itself
    for r in (reduce_1, reduce_2):
        assert r.args[0].target == torch.ops.aten.clone.default and r.args[0].args == (grad, )


def test_add_grad_reduce_rejects_a_mismatched_output_index():
    graph = Graph()
    grad_a = graph.placeholder("grad_a")
    grad_b = graph.placeholder("grad_b")
    graph.output((grad_a, grad_b))

    with pytest.raises(RuntimeError, match="expected"):
        add_grad_reduce(graph, grad_a, 1, _fake_reduce, extra_args=[0, 1])
