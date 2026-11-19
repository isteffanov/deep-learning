from dl_lib.engine.value import Value
from dl_lib.engine.graph import draw_dot

# i fcked up a bit here, i already added the labels in the last task
def main() -> int:
    a = Value(1.0, "a")
    b = Value(2.0, "b")

    c = a + b
    d = a * c

    output = d + d
    output.label = "output"

    print(f"Output: {output}")
    print(f"Output Grad: {output.grad}")
    print(f"D Grad: {d.grad}")

    graph = draw_dot(output)
    graph.render('plots/week04/task04', format='png', cleanup=True)

    return 0