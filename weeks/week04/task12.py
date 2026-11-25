from dl_lib.engine.value import Value


def main() -> int:

    a = Value(data=3)
    b = a + a

    b.backward()

    print(f"b={b.data}")
    print(f"a.grad={a.grad}")

    return 0