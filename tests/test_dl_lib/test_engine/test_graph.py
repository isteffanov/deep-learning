from dl_lib.engine.value import Value
from dl_lib.engine.graph import trace, draw_dot, top_sort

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

def test_draw_dot_when_called_on_expression_then_renders_a_record_node_per_value_and_an_op_node_per_operation():
    # Arrange
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = a + b
    c.label = "c"
    expected_a_record = "{ a | data: 2.0000 | grad: 0.0000 }"
    expected_b_record = "{ b | data: -3.0000 | grad: 0.0000 }"
    expected_c_record = "{ c | data: -1.0000 | grad: 0.0000 }"
    expected_op_count = 1

    # Act
    dot = draw_dot(c)
    source = dot.source

    # Assert
    assert expected_a_record in source
    assert expected_b_record in source
    assert expected_c_record in source
    assert source.count('label="+"') == expected_op_count

def test_draw_dot_when_called_on_leaf_then_renders_only_one_record_node_and_no_op_node():
    # Arrange
    a = Value(2.0, label="a")
    expected_a_record = "{ a | data: 2.0000 | grad: 0.0000 }"
    expected_node_count = 1

    # Act
    dot = draw_dot(a)
    source = dot.source

    # Assert
    assert expected_a_record in source
    assert source.count("shape=record") == expected_node_count
    assert source.count("label=") == expected_node_count

# Topo Sort

def test_top_sort_when_called_on_leaf_then_returns_only_that_node():
    # Arrange
    a = Value(2.0)
    expected = [a]

    # Act
    actual = top_sort(a)

    # Assert
    assert actual == expected

def test_top_sort_when_called_on_expression_then_every_operand_precedes_its_result():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    e = a * b
    d = e + c

    # Act
    order = top_sort(d)

    # Assert
    assert order.index(a) < order.index(e)
    assert order.index(b) < order.index(e)
    assert order.index(e) < order.index(d)
    assert order.index(c) < order.index(d)
    assert order[-1] == d

def test_top_sort_when_a_value_feeds_two_parents_then_it_appears_only_once():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = a + b
    d = a * b
    e = c + d

    # Act
    order = top_sort(e)

    # Assert
    expected_count = 1
    assert order.count(a) == expected_count
    assert order.count(b) == expected_count
    assert order.index(a) < order.index(c)
    assert order.index(b) < order.index(c)
    assert order.index(a) < order.index(d)
    assert order.index(b) < order.index(d)
    assert order[-1] == e