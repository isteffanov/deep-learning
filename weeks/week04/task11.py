from dl_lib.engine.graph import top_sort


def main() -> int:

    a = _OverwritingValue(data=3)
    b = a + a

    b.backward()

    print(f"b={b.data}")
    print(f"a.grad={a.grad}")

    return 0

class _OverwritingValue:
    def __init__(self, data):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = None

    def __add__(self, other):
        out = _OverwritingValue(self.data + other.data)
        out._prev = (self, other)

        def _backward():
            self.grad = out.grad
            other.grad = out.grad

        out._backward = _backward
        return out

    def backward(self):
        self.grad = 1.0

        for node in list(reversed(top_sort(self))):
            node._backward()