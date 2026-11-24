import pytest
from dl_lib.engine.value import Value

def test_init_when_constructed_with_data_then_stores_it():
    # Arrange
    expected = 2.0

    # Act
    actual = Value(2.0).data

    # Assert
    assert actual == expected

def test_init_when_constructed_without_label_then_label_defaults_to_empty_string():
    # Arrange
    expected = ""

    # Act
    actual = Value(2.0).label

    # Assert
    assert actual == expected

def test_init_when_constructed_with_label_then_stores_it():
    # Arrange
    expected = "a"

    # Act
    actual = Value(2.0, label="a").label

    # Assert
    assert actual == expected

def test_init_when_constructed_then_grad_defaults_to_zero():
    # Arrange
    expected = 0.0

    # Act
    actual = Value(2.0).grad

    # Assert
    assert actual == expected

def test_repr_when_printed_then_shows_data():
    # Arrange
    value = Value(2.0)
    expected = "Value(data=2.0)"

    # Act
    actual = repr(value)

    # Assert
    assert actual == expected

def test_repr_when_data_is_negative_then_shows_the_negative_sign():
    # Arrange
    value = Value(-3.0)
    expected = "Value(data=-3.0)"

    # Act
    actual = repr(value)

    # Assert
    assert actual == expected

def test_add_when_two_values_added_then_data_is_sum():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    expected = -1.0

    # Act
    actual = (a + b).data

    # Assert
    assert actual == expected

def test_add_when_two_values_added_then_result_tracks_operands_and_op():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    expected_prev = {a, b}
    expected_op = "+"

    # Act
    out = a + b

    # Assert
    assert out._prev == expected_prev
    assert out._op == expected_op

def test_add_when_value_added_to_float_then_data_is_sum():
    # Arrange
    a = Value(2.0)
    expected = 5.0

    # Act
    actual = (a + 3.0).data

    # Assert
    assert actual == expected

def test_radd_when_float_added_to_value_then_data_is_sum():
    # Arrange
    a = Value(2.0)
    expected = 5.0

    # Act
    actual = (3.0 + a).data

    # Assert
    assert actual == expected

def test_mul_when_two_values_multiplied_then_data_is_product():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    expected = -6.0

    # Act
    actual = (a * b).data

    # Assert
    assert actual == expected

def test_mul_when_two_values_multiplied_then_result_tracks_operands_and_op():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    expected_prev = {a, b}
    expected_op = "*"

    # Act
    out = a * b

    # Assert
    assert out._prev == expected_prev
    assert out._op == expected_op

def test_mul_when_value_multiplied_by_float_then_data_is_product():
    # Arrange
    a = Value(2.0)
    expected = 6.0

    # Act
    actual = (a * 3.0).data

    # Assert
    assert actual == expected

def test_rmul_when_float_multiplied_by_value_then_data_is_product():
    # Arrange
    a = Value(2.0)
    expected = 6.0

    # Act
    actual = (3.0 * a).data

    # Assert
    assert actual == expected

# Tanh

def test_tanh_when_called_then_data_matches_hand_calculation():
    # Arrange
    value = Value(0.0)
    expected = 0.0

    # Act
    actual = value.tanh().data

    # Assert
    assert pytest.approx(actual) == expected

def test_tanh_when_called_then_result_tracks_operand_and_op():
    # Arrange
    value = Value(0.0)
    expected_prev = {value}
    expected_op = "tanh"

    # Act
    out = value.tanh()

    # Assert
    assert out._prev == expected_prev
    assert out._op == expected_op
