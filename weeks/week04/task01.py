from dl_lib.engine.value import Value

# operator precedence is still respected
def main() -> int:
    a = Value(2.0)
    b = Value(3.0)
    c = Value(40.0)

    print(f"a={a}")
    print(f"b={b}")
    print(f"c={c}")
    print(f"a + b={a + b}")
    print(f"b * c={b * c}")
    print(f"a * b + c={a * b + c}")
    print(f"a + b * c={a + b * c}")

    return 0