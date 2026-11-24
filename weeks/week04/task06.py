import numpy as np

from dl_lib.engine.value import Value
from dl_lib.perceptron.functional import gradient_descent_step

def main() -> int:
    a = Value(1.0, "a")
    b = Value(2.0, "b")

    c = a + b
    c.label = "c"
    d = a * c
    d.label = "d"


    output = d + d
    output.label = "output"

    output.grad = 1.0
    d.grad = 2.0 # d + d = output, output.grad = 1.0
    c.grad = 2.0 # a * c = d, c.grad = a.data * d.grad
    a.grad = 6.0 # a * c = d, a.grad = c.data * d.grad

    b.grad = 2.0 # a + b = c, c.grad = 2.0
    a.grad = 8.0 # a + b = c, c.grad = 2.0 + a.grad = 6.0

    print("Output:", output)

    a_new = Value(a.data - 0.01 * a.grad, "a_new")
    b_new = Value(b.data - 0.01 * b.grad, "b_new")

    c_new = a_new + b_new
    c_new.label = "c_new"

    d_new = a_new * c_new
    d_new.label = "d_new"

    output_new = d_new + d_new
    output_new.label = "output_new"

    print("new Output:", output_new)

    return 0