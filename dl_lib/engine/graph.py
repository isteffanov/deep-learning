from graphviz import Digraph

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # only for type hints
    from dl_lib.engine.value import Value

# value -> nodes, edges
def trace(value: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    if value is None:
        return set(), set()

    if value._prev is None:
        return {value}, set()

    nodes, edges = {value}, set()
    for child in value._prev:
        child_nodes, child_edges = trace(child)
        nodes |= child_nodes
        edges |= child_edges | {(child, value)}

    return nodes, edges

def draw_dot(value: Value) -> Digraph:
    dot = Digraph(graph_attr={"rankdir": "LR"}, format='png')

    nodes, edges = trace(value)

    to_str = {
        node: "{{ {} | data: {:.4f} | grad: {:.4f} }}".format(node.label, node.data, node.grad)
        for node in nodes
    }

    # value nodes
    for node in nodes:
        dot.node(str(id(node)), label=to_str[node], shape="record")

    # op nodes and edge from op to node
    node_to_ops = { str(id(node)): node._op for node in nodes if node._op is not None }
    for node, op in node_to_ops.items():
        dot.node(node + str(id(op)), label=op)
        dot.edge(node + str(id(op)), node)

    # from left to op
    for left, right in edges:
        op = right._op
        if op is not None:
            dot.edge(str(id(left)), str(id(right)) + str(id(op)))

    return dot

def top_sort(value: Value) -> list[Value]:
    stack = []

    for child in value._prev if value._prev is not None else []:
        for grand_child in top_sort(child):
            if grand_child not in stack:
                stack.append(grand_child)

    if value not in stack:
        stack.append(value)

    return stack