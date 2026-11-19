from dl_lib.engine.value import Value
from dl_lib.engine.graph import trace

def test_trace_when_called_on_leaf_then_returns_only_that_node_and_no_edges():
    # Arrange
    a = Value(2.0)
    expected_nodes = {a}
    expected_edges = set()

    # Act
    actual_nodes, actual_edges = trace(a)

    # Assert
    assert actual_nodes == expected_nodes
    assert actual_edges == expected_edges

def test_trace_when_called_on_expression_then_returns_every_node_and_edge():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    e = a * b
    d = e + c
    expected_nodes = {a, b, c, d, e}
    expected_edges = {(a, e), (b, e), (e, d), (c, d)}

    # Act
    actual_nodes, actual_edges = trace(d)

    # Assert
    assert actual_nodes == expected_nodes
    assert actual_edges == expected_edges

def test_trace_when_a_value_feeds_two_parents_then_it_is_visited_only_once():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = a + b
    d = a * b
    e = c + d
    expected_nodes = {a, b, c, d, e}
    expected_edges = {(a, c), (b, c), (a, d), (b, d), (c, e), (d, e)}

    # Act
    actual_nodes, actual_edges = trace(e)

    # Assert
    assert actual_nodes == expected_nodes
    assert actual_edges == expected_edges