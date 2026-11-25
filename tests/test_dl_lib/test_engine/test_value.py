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

# Backward

def test_backward_when_called_on_sum_of_distinct_values_then_each_operand_gets_gradient_one():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = a + b
    expected_a_grad = 1.0
    expected_b_grad = 1.0

    # Act
    c.backward()

    # Assert
    assert a.grad == expected_a_grad
    assert b.grad == expected_b_grad

def test_backward_when_called_then_root_gradient_is_one():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = a + b
    expected = 1.0

    # Act
    c.backward()

    # Assert
    assert c.grad == expected

def test_backward_when_called_on_product_of_distinct_values_then_each_operand_gets_the_others_data():
    # Arrange
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b
    expected_a_grad = -3.0
    expected_b_grad = 2.0

    # Act
    c.backward()

    # Assert
    assert a.grad == expected_a_grad
    assert b.grad == expected_b_grad

def test_backward_when_called_on_tanh_then_operand_gets_the_local_tanh_derivative():
    # Arrange
    a = Value(0.0)
    t = a.tanh()
    expected = 1.0

    # Act
    t.backward()

    # Assert
    assert pytest.approx(a.grad) == expected

def test_backward_when_value_is_reused_then_its_gradient_accumulates_across_every_use():
    # Arrange
    a = Value(3.0)
    b = a + a
    expected = 2.0

    # Act
    b.backward()

    # Assert
    assert a.grad == expected

# Pow

def test_pow_when_raised_to_float_power_then_data_matches_hand_calculation():
    # Arrange
    a = Value(2.0)
    expected = 8.0

    # Act
    actual = (a**3.0).data

    # Assert
    assert actual == expected

def test_pow_when_backward_called_then_operand_gradient_matches_power_rule():
    # Arrange
    a = Value(2.0)
    out = a**3.0
    expected = 3.0 * 2.0**2.0

    # Act
    out.backward()

    # Assert
    assert a.grad == expected

# True Div

def test_true_div_when_value_divided_by_float_then_data_matches_hand_calculation():
    # Arrange
    a = Value(6.0)
    expected = 3.0

    # Act
    actual = (a / 2.0).data

    # Assert
    assert actual == expected

def test_true_div_when_value_divided_by_value_then_data_matches_hand_calculation():
    # Arrange
    a = Value(6.0)
    b = Value(2.0)
    expected = 3.0

    # Act
    actual = (a / b).data

    # Assert
    assert actual == expected

# Exp

def test_exp_when_called_then_data_matches_hand_calculation():
    # Arrange
    a = Value(0.0)
    expected = 1.0

    # Act
    actual = a.exp().data

    # Assert
    assert actual == expected

def test_exp_when_backward_called_then_operand_gradient_equals_its_own_result():
    # Arrange
    a = Value(2.0)
    out = a.exp()
    expected = out.data

    # Act
    out.backward()

    # Assert
    assert pytest.approx(a.grad) == expected
