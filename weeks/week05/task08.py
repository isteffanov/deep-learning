from dl_lib.engine.value import Value
from dl_lib.engine.mlp.mlp import MLP

def main() -> int:

    mlp = MLP(3, [4, 4, 1])
    feature_data = dataset()["features"]
    target_data = dataset()["targets"]

    for epoch in range(20):

        predictions = []
        for features in feature_data:
            prediction = mlp(features)
            predictions.append(prediction)

        loss = mse(predictions, target_data)

        for p in mlp.parameters():
            p.grad = 0

        loss.backward()

        for p in mlp.parameters():
            p.data -= p.grad * 0.05

        print(f"epoch {epoch} | loss: {loss} | sum(|grads|) = {sum(abs(p.grad) for p in mlp.parameters())}")

    return 0

def mse(predictions, targets):
    res = Value(0)
    for p, t in zip(predictions, targets):
        res += (t + (-1 * p)) ** 2

    return res

def dataset():
    return {
        "features":  [
            [Value(2.0), Value(3.0), Value(-1.0)],
            [Value(3.0), Value(-1.0), Value(0.5)],
            [Value(0.5), Value(1.0), Value(1.0)],
            [Value(1.0), Value(1.0), Value(-1.0)]
        ],
        "targets": [
            Value(1.0),
            Value(-1.0),
            Value(-1.0),
            Value(1.0)
        ]
    }

if __name__ == "__main__":
    main()
