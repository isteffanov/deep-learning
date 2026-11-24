import math


class Value:
    data: float
    label: str
    grad: float

    _prev = None
    _op = None

    def __init__(self, data: float, label: str = "") -> None:
        self.data = data
        self.label = label
        self.grad = 0.0

    def tanh(self):
        res = Value(data=math.tanh(self.data), label=f"tanh({self.label})")
        res._prev = {self}
        res._op = "tanh"

        return res

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other: Value | float | int) -> Value:
        if isinstance(other, float) or isinstance(other, int):
            other = Value(other)

        return Value._add(self, other)

    def __radd__(self, other: Value | float | int) -> Value:
        if isinstance(other, float) or isinstance(other, int):
            other = Value(other)

        return Value._add(self, other)

    def __mul__(self, other: Value | float | int) -> Value:
        if isinstance(other, float) or isinstance(other, int):
            other = Value(other)

        return Value._mul(self, other)

    def __rmul__(self, other: Value | float | int) -> Value:
        if isinstance(other, float) or isinstance(other, int):
            other = Value(other)

        return Value._mul(self, other)

    @staticmethod
    def _add(this: Value, that: Value) -> Value:
        value = Value(this.data + that.data)
        value._prev = {this, that}
        value._op = "+"

        return value

    @staticmethod
    def _mul(this: Value, that: Value) -> Value:
        value = Value(this.data * that.data)
        value._prev = {this, that}
        value._op = "*"

        return value