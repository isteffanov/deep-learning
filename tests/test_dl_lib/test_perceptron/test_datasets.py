import pytest
import numpy as np

from dl_lib.perceptron import datasets


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, []),
        (1, [([0], 0)]),
        (2, [([0], 0), ([1], 2)]),
        (3, [([0], 0), ([1], 2), ([2], 4)]),
        (4, [([0], 0), ([1], 2), ([2], 4), ([3], 6)]),
    ],
)
def test_when_called_then_returns_n_consecutive_x_and_2x_pairs(n, expected):
	actual = datasets.create_dataset(n)

	assert expected == actual

# AND dataset
def test_and_dataset_when_called_then_returns_the_and_truth_table():
    # Arrange
    expected_targets = [0.0, 0.0, 0.0, 1.0]

    # Act
    actual = datasets.and_dataset()

    # Assert
    assert [y for _, y in actual] == expected_targets
    np.testing.assert_array_equal(
        np.array([x for x, _ in actual]),
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
    )

# OR dataset

def test_or_dataset_when_called_then_returns_the_or_truth_table():
    # Arrange
    expected_targets = [0.0, 1.0, 1.0, 1.0]

    # Act
    actual = datasets.or_dataset()

    # Assert
    assert [y for _, y in actual] == expected_targets
    np.testing.assert_array_equal(
        np.array([x for x, _ in actual]),
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
    )

# NAND dataset

def test_nand_dataset_when_called_then_returns_the_nand_truth_table():
    # Arrange
    expected_targets = [1.0, 1.0, 1.0, 0.0]

    # Act
    actual = datasets.nand_dataset()

    # Assert
    assert [y for _, y in actual] == expected_targets
    np.testing.assert_array_equal(
        np.array([x for x, _ in actual]),
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
    )