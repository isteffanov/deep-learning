from dl_lib.engine.value import Value

def test_value_when_constructed_with_data_then_stores_it():
    # Arrange
    expected = 2.0

    # Act
    actual = Value(2.0).data

    # Assert
    assert actual == expected

def test_value_when_constructed_without_label_then_label_defaults_to_empty_string():
    # Arrange
    expected = ""

    # Act
    actual = Value(2.0).label

    # Assert
    assert actual == expected

def test_value_when_constructed_with_label_then_stores_it():
    # Arrange
    expected = "a"

    # Act
    actual = Value(2.0, label="a").label

    # Assert
    assert actual == expected

def test_value_when_constructed_then_grad_defaults_to_zero():
    # Arrange
    expected = 0.0

    # Act
    actual = Value(2.0).grad

    # Assert
    assert actual == expected