from dl_lib.engine.value import Value

from dl_lib.engine.graph import draw_dot, trace

def main() -> int:

    a = Value(1.0, label='a')
    b = Value(2.0, label='b')
    c = Value(3.0, label='c')

    d = a + a
    d.label = 'd'
    e = b * c
    e.label = 'e'
    f = e * d
    f.label = 'f'

    g = f + a
    g.label = 'g'

    graph = draw_dot(g)
    nodes, edges = trace(g)

    print(f"Nodes: {len(nodes)}, Edges: {len(edges)}")

    graph.render('plots/week04/task03', format='png', cleanup=True)

    return 0