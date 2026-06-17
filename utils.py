# utils.py

import json
import math
import random


def init(layers: list[int], parameter_size: int, data_path: str, seed: int | None = None, *_, **__) -> None:
    random.seed(seed)
    weights: list[list[list[float]]] = []
    hidden_weights: list[list[list[float]]] = []
    biases: list[list[float]] = []

    for layer_i, layer in enumerate(layers):
        weight_l: list[list[float]] = []
        hidden_weight_l: list[list[float]] = []
        bias_l: list[float] = []

        for neuron in range(layer):
            weight: list[float] = [random.uniform(-0.5, 0.5) for _ in range(parameter_size if layer_i == 0 else layers[layer_i - 1])]
            hidden_weight: list[float] = [random.uniform(-0.5, 0.5) for _ in range(layer)]
            bias: float = random.uniform(-0.5, 0.5)

            weight_l.append(weight)
            hidden_weight_l.append(hidden_weight)
            bias_l.append(bias)

        weights.append(weight_l)
        hidden_weights.append(hidden_weight_l)
        biases.append(bias_l)

    with open(data_path, 'w') as file:
        json.dump({
            "weights": weights,
            "hidden_weights": hidden_weights,
            "biases": biases
        }, file, indent=4)


def generate_dataset(data_path: str | None = None, seed: int | None = None, sample_size: int = 10, *_, **__) -> tuple[list[list[list[float]]], list[list[float]]]:
    random.seed(seed)
    samples: list[list[list[float]]] = []
    actuals: list[list[float]] = []

    for i in range(sample_size):
        a: int = random.randint(0, 1)
        b: int = random.randint(0, 1)
        c: int = random.randint(0, 1)
        d: int = random.randint(0, 1)
        e: int = random.randint(0, 1)

        
        sample: list[list[float]] = [[a], [b], [c], [d], [e]]


        # MAP = lambda x: [int(x<0.5), int(x>=0.5 and x<1), int(x>=1)]

        actual: list[float] = [a+b+c+d+e]


        samples.append(sample)
        actuals.append(actual)


    if data_path is not None:
        with open(data_path) as file:
            data = json.load(file)
        with open(data_path, 'w') as file:
            try: data["samples"].append(samples)
            except: data["samples"] = samples
            try: data["actuals"].append(actuals)
            except: data["actuals"] = actuals
            
            json.dump(data, file, indent=4)

    return (samples, actuals)


