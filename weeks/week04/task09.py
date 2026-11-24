from dl_lib.engine.value import Value
from dl_lib.engine.graph import draw_dot

def main() -> int:

    x1 = Value(2.0, "x1")
    x2 = Value(0.0, "x2")

    w1 = Value(-3.0, "w1")
    w2 = Value(1.0, "w2")

    bias = Value(6.8813735870195432, "bias")

    x1_w1 = x1 * w1
    x1_w1.label = "x1 * w1"

    x2_w2 = x2 * w2
    x2_w2.label = "x2 * w2"

    x1_w1_plus_x2_w2 = x1_w1 + x2_w2
    x1_w1_plus_x2_w2.label = "x1 * w1 + x2 * w2"

    logit = x1_w1_plus_x2_w2 + bias
    logit.label = "logit"

    output = logit.tanh()

    output.grad = 1.0

    logit.grad = 1 - (output.data * output.data)

    bias.grad = logit.grad
    x1_w1_plus_x2_w2.grad = logit.grad

    x1_w1.grad = x1_w1_plus_x2_w2.grad
    x2_w2.grad = x1_w1_plus_x2_w2.grad

    x1.grad = w1.data * x1_w1.grad
    w1.grad = x1.data * x1_w1.grad

    x2.grad = w2.data * x2_w2.grad
    w2.grad = x2.data * x2_w2.grad

    print(f"x1.grad = {x1.grad}")
    print(f"w1.grad = {w1.grad}")
    print(f"x2.grad = {x2.grad}")
    print(f"w2.grad = {w2.grad}")

    graph = draw_dot(output)
    graph.render('plots/week04/task09', format='png', cleanup=True)

    return 0