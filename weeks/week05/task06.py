from dl_lib.engine.value import Value
from dl_lib.engine.mlp.mlp import MLP

def main() -> int:

    mlp = MLP(3, [4, 4, 1])
    feature_data = dataset()["features"]
    target_data = dataset()["targets"]

    predictions = []
    for features in feature_data:
        prediction = mlp(features)
        predictions.append(prediction)

    print(f"predictions: {predictions}")
    print(f"mse loss: {mse(predictions, target_data)}")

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
