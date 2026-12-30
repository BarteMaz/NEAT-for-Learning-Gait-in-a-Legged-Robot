import math
from pathlib import Path

import neat


def plain_tanh(x):
    return math.tanh(x)

def soft_tanh(x):
    # (2026-12-27) gentler slope: |output| > 0.9 only for |x| > 2.94 (plain_tanh: 1.47, built-in tanh of neat-python: 0.59)
    return math.tanh(0.5 * x)

_ACTIVATION_FUNCTIONS_REGISTRY = {
    "plain_tanh": plain_tanh,
    "soft_tanh": soft_tanh,
}

def load_neat_config(path: Path):
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        path
    )
    for name, func in _ACTIVATION_FUNCTIONS_REGISTRY.items():
        neat_config.genome_config.add_activation(name, func)
    return neat_config