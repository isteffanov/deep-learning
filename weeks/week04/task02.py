from dl_lib.engine.value import Value


def main() -> int:
    a = Value(2)
    b = Value(-10)
    c = Value(-6)

    d = a + b
    print(f"d = {d}")
    print(f"d._op = {d._op}")
    print(f"d._prev = {sorted(d._prev, key=lambda x: x.data)}")
    print()

    e = a * c
    print(f"e = {e}")
    print(f"e._op = {e._op}")
    print(f"e._prev = {sorted(e._prev, key=lambda x: x.data)}")
    return 0