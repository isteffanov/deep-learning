from dl_lib.engine.value import Value


def main() -> int:

    x1 = Value(2, label="x1")
    w1 = Value(1, label="w1")

    x1_w1 = x1 * w1

    logit = x1_w1.tanh()
    logit.backward()
    print(f"o (built-in)")
    print(f"logit={logit}")
    print(f"x1.grad={x1.grad}")
    print(f"w1.grad={w1.grad}")
    print()

    x1 = Value(2, label="x1")
    w1 = Value(1, label="w1")

    x1_w1 = x1 * w1

    # (e ^ 2x) - 1 / (e ^ 2x) + 1
    two_x = 2 * x1_w1
    e_2x = two_x.exp()

    e_2x_m1 = e_2x + (-1)
    e_2x_p1 = e_2x + 1

    logit = e_2x_m1 / e_2x_p1
    logit.backward()


    print(f"o (decomposed)")
    print(f"logit={logit}")
    print(f"x1.grad={x1.grad}")
    print(f"w1.grad={w1.grad}")

    return 0