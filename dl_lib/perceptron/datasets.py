
def create_dataset(n: int) -> list[tuple[list[int], int]]:
    return list(map(lambda x: ([x], 2*x), range(n)))

def and_dataset() -> list[tuple[list[float], float]]:
    return [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 0.0),
        ([1.0, 0.0], 0.0),
        ([1.0, 1.0], 1.0),
    ]

def or_dataset() -> list[tuple[list[float], float]]:
    return [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 1.0),
    ]

def nand_dataset() -> list[tuple[list[float], float]]:
    return [
        ([0.0, 0.0], 1.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 0.0),
    ]

def xor_dataset() -> list[tuple[list[float], float]]:
    return [
        ([0.0, 0.0], 0.0),
        ([0.0, 1.0], 1.0),
        ([1.0, 0.0], 1.0),
        ([1.0, 1.0], 0.0),
    ]

def square_dataset(from_int, to_int_incl) -> list[tuple[list[float], float]]:
    return list(map(lambda x: (x, x **2), range(from_int, to_int_incl + 1)))