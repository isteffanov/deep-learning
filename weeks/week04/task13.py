from dl_lib.engine.value import Value


def main() -> int:
    a = Value(data=3)

    print(f"a + 1: {a + 1}")
    print(f"1 + a: {1 + a}")
    print(f"a * 2: {a * 2}")
    print(f"2 * a: {2 * a}")
    print(f"a ** 2: {a ** 2}")
    print(f"a / 2: {a / 2}")
    print(f"a.exp(): {a.exp()}")

    return 0