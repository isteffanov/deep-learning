import numpy as np

from dl_lib.engine.value import Value
from dl_lib.perceptron.functional import numerical_gradient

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

    print("Derivatives by hand:")
    print(f"a.grad: {a.grad}, b.grad: {b.grad}, c.grad: {c.grad}, d.grad: {d.grad}")
    print()

    manual_der(a, b, c, d)
    return 0

def manual_der(a_val, b_val, c_val, d_val):
    a_grad, b_grad, c_grad = 3 * [0.0]

    d_grad = numerical_gradient(lambda p: expr_get_output(*p), np.array([d_val.data]))[0]

    da, dc = numerical_gradient(lambda p: expr_get_d(*p), np.array([a_val.data, c_val.data]))
    a_grad += da * d_grad
    c_grad += dc * d_grad

    da, db = numerical_gradient(lambda p: expr_get_c(*p), np.array([a_val.data, b_val.data]))
    a_grad += da * c_grad
    b_grad += db * c_grad

    print("Manual Derivatives:")
    print(f"a_grad: {a_grad}, b_grad: {b_grad}, c_grad: {c_grad}, d_grad: {d_grad}")

def expr_get_c(a, b):
    return a + b

def expr_get_d(a, c):
    return a * c

def expr_get_output(d):
    return d + d
