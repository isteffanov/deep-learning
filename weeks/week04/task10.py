from dl_lib.engine.value import Value

def main() -> int:
    a = Value(3.0)
    b = Value(4.0)
    c = a + b

    c.backward()

    print(f"c={c}")
    print(f"a.grad={a.grad}")
    print(f"b.grad={b.grad}")

    return 0