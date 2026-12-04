"""Structure of a genome: what the network really uses, not only how many genes it carries.

A genome keeps disabled connections and nodes that no longer lie on any path from an input to an
output. Counting raw genes therefore overstates the network. The measures here follow the graph
of ENABLED connections:

- reachable from the inputs: walking forward from the input pins,
- leading to an output: walking backward from the output nodes,
- effective = both; an effective connection lies on some input -> output path.

An output that no input reaches gets a constant value (activation of its bias, or of constants
from hidden nodes without inputs). With VELOCITY_CONTROL a constant output is a constant joint
velocity, so the joint drives into its limit and stays there.
"""

from collections import defaultdict
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class GenomeStructure:
    hidden_nodes: int  # all node genes that are not outputs
    connections: int  # all connection genes, enabled or not
    enabled_connections: int
    effective_hidden_nodes: int  # hidden nodes on an input -> output path
    effective_connections: int  # enabled connections on an input -> output path
    connected_outputs: int  # outputs reachable from at least one input
    used_inputs: int  # inputs from which at least one output is reachable


STRUCTURE_FIELDS = [f.name for f in fields(GenomeStructure)]


def _reach(start: set[int], edges: dict[int, list[int]]) -> set[int]:
    """Nodes reachable from `start` (including `start`) along `edges`."""
    reached = set(start)
    frontier = list(start)
    while frontier:
        node = frontier.pop()
        for nxt in edges.get(node, ()):
            if nxt not in reached:
                reached.add(nxt)
                frontier.append(nxt)
    return reached


def genome_structure(genome, input_keys, output_keys) -> GenomeStructure:
    """Structure measures of a neat-python genome (DefaultGenome or anything with the same
    `nodes` and `connections` dictionaries); input_keys and output_keys as in the genome config."""
    inputs, outputs = set(input_keys), set(output_keys)
    enabled = [key for key, connection in genome.connections.items() if connection.enabled]

    forward, backward = defaultdict(list), defaultdict(list)
    for source, target in enabled:
        forward[source].append(target)
        backward[target].append(source)

    from_inputs = _reach(inputs, forward)
    to_outputs = _reach(outputs, backward)

    hidden = [key for key in genome.nodes if key not in outputs]
    return GenomeStructure(
        hidden_nodes=len(hidden),
        connections=len(genome.connections),
        enabled_connections=len(enabled),
        effective_hidden_nodes=sum(1 for key in hidden if key in from_inputs and key in to_outputs),
        effective_connections=sum(1 for s, t in enabled if s in from_inputs and t in to_outputs),
        connected_outputs=sum(1 for key in outputs if key in from_inputs),
        used_inputs=sum(1 for key in inputs if key in to_outputs),
    )


def structure_history(run) -> list[GenomeStructure]:
    """Structure of the best genome of every generation of a RunData."""
    genome_config = run.neat_config.genome_config
    return [
        genome_structure(genome, genome_config.input_keys, genome_config.output_keys)
        for genome in run.best_genomes
    ]
