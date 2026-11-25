import math
from dl_lib.engine.graph import top_sort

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
        self._backward = lambda: None

    def tanh(self):
        res = Value(data=math.tanh(self.data), label=f"tanh({self.label})")
        res._prev = {self}
        res._op = "tanh"

        def _backward():
            self.grad += (1 - res.data ** 2) * res.grad

        res._backward = _backward
        return res

    def exp(self):
        res = Value(data=math.exp(self.data), label=f"exp({self.label})")
        res._prev = {self}
        res._op = "exp"

        def _backward():
            self.grad += res.data * res.grad

        res._backward = _backward
        return res

    def backward(self):
        self.grad = 1.0

        for node in list(reversed(top_sort(self))):
            node._backward()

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

    def __pow__(self, exponent: float) -> Value:
        res = Value(data=math.pow(self.data, exponent), label=f"{self.label} ^ {exponent})")
        res._prev = {self}
        res._op = "pow"

        def _backward():
            self.grad += exponent * self.data ** (exponent - 1) * res.grad

        res._backward = _backward
        return res

    def __truediv__(self, other: Value | float | int) -> Value:
        if isinstance(other, float) or isinstance(other, int):
            other = Value(other)

        res = Value(data=self.data / other.data, label=f"{self.label} / {other}")
        res._prev = {self, other}
        res._op = "/"

        def _backward():
            self.grad += (1 / other.data) * res.grad
            other.grad += (-self.data / (other.data ** 2)) * res.grad

        res._backward = _backward
        return res


    @staticmethod
    def _add(this: Value, that: Value) -> Value:
        value = Value(this.data + that.data, label=f"{this.label} + {that.label}")
        value._prev = {this, that}
        value._op = "+"

        def _backward():
            this.grad += value.grad
            that.grad += value.grad

        value._backward = _backward
        return value

    @staticmethod
    def _mul(this: Value, that: Value) -> Value:
        value = Value(this.data * that.data, label=f"{this.label} * {that.label}")
        value._prev = {this, that}
        value._op = "*"

        def _backward():
            this.grad += value.grad * that.data
            that.grad += value.grad * this.data

        value._backward = _backward

        return value