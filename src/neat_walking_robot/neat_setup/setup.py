import math
from pathlib import Path

import neat


def plain_tanh(x):
    return math.tanh(x)

_ACTIVATION_FUNCTIONS_REGISTRY = {
    "plain_tanh": plain_tanh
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