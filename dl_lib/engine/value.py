

class Value:
    data: float
    label: str
    grad: float

    def __init__(self, data: float, label: str = "") -> None:
        self.data = data
        self.label = label
        self.grad = 0.0

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other: Value) -> Value:
        return Value(self.data + other.data)

    def __mul__(self, other):
        return Value(self.data * other.data)