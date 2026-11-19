from dl_lib.engine.value import Value

# value -> nodes, edges
def trace(value: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    if value is None:
        return set(), set()

    if value._prev is None:
        return {value}, set()

    left, right = value._prev

    left_nodes, left_edges = trace(left)
    right_nodes, right_edges = trace(right)

    return left_nodes | right_nodes | { value }, left_edges | right_edges | {(left, value), (right, value)}