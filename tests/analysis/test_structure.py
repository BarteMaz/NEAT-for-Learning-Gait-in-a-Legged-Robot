"""Tests for the genome structure measures (analysis/structure.py).

Contract (agreed 2026-12-03):
- only ENABLED connections form the graph; a disabled gene still counts in `connections`,
- hidden_nodes = node genes that are not outputs; connections / enabled_connections = genes,
- connected_outputs = outputs reachable from at least one input along enabled connections
  (an output fed only by a hidden node without inputs is NOT connected: its value is a constant),
- used_inputs = inputs from which at least one output is reachable,
- effective_connections / effective_hidden_nodes = enabled connections / hidden nodes lying on
  an input -> output path (dead branches do not count),
- works on real neat-python genomes (keys from the genome config).
Hand-made genomes use the neat-python key convention: inputs -1, -2, ..., outputs 0, 1, ...
"""

import re
from pathlib import Path
from types import SimpleNamespace

import neat
import pytest

from neat_walking_robot.analysis.structure import GenomeStructure, genome_structure
from neat_walking_robot.neat_setup import load_neat_config

INPUTS = [-1, -2, -3]
OUTPUTS = [0, 1]
REPO_ROOT = Path(__file__).resolve().parents[2]


def genome(connections: dict[tuple[int, int], bool], hidden=()) -> SimpleNamespace:
    nodes = {key: object() for key in [*OUTPUTS, *hidden]}
    return SimpleNamespace(nodes=nodes, connections={k: SimpleNamespace(enabled=e) for k, e in connections.items()})


def measure(g) -> GenomeStructure:
    return genome_structure(g, INPUTS, OUTPUTS)


def test_genome_without_connections():
    s = measure(genome({}))
    assert s == GenomeStructure(hidden_nodes=0, connections=0, enabled_connections=0, effective_hidden_nodes=0,
                                effective_connections=0, connected_outputs=0, used_inputs=0)


def test_direct_input_output_connection():
    s = measure(genome({(-1, 0): True}))
    assert (s.connected_outputs, s.used_inputs, s.effective_connections) == (1, 1, 1)


def test_disabled_connection_is_a_gene_but_not_an_edge():
    s = measure(genome({(-1, 0): False}))
    assert (s.connections, s.enabled_connections) == (1, 0)
    assert (s.connected_outputs, s.used_inputs, s.effective_connections) == (0, 0, 0)


def test_output_fed_only_by_a_hidden_node_without_inputs_is_not_connected():
    """The example of 2026-12-03: output 1 gets only the constant of node 7."""
    s = measure(genome({(-1, 5): True, (-2, 5): True, (5, 0): True, (7, 1): True}, hidden=(5, 7)))
    assert s.connected_outputs == 1
    assert s.hidden_nodes == 2
    assert s.effective_hidden_nodes == 1
    assert s.effective_connections == 3
    assert s.used_inputs == 2


def test_path_through_a_hidden_node():
    s = measure(genome({(-1, 5): True, (5, 0): True}, hidden=(5,)))
    assert (s.connected_outputs, s.used_inputs, s.effective_hidden_nodes, s.effective_connections) == (1, 1, 1, 2)


def test_dead_branch_is_not_effective():
    """-1 -> 5 with no way on from 5: the input is used by nothing that reaches an output."""
    s = measure(genome({(-1, 5): True, (-2, 0): True}, hidden=(5,)))
    assert s.enabled_connections == 2
    assert s.effective_connections == 1
    assert s.effective_hidden_nodes == 0
    assert s.used_inputs == 1


def test_disabled_link_in_the_middle_breaks_the_path():
    s = measure(genome({(-1, 5): True, (5, 0): False}, hidden=(5,)))
    assert (s.connected_outputs, s.used_inputs, s.effective_connections) == (0, 0, 0)


def test_longer_chain_and_shared_output():
    s = measure(genome({(-1, 5): True, (5, 6): True, (6, 0): True, (-2, 0): True, (-3, 1): True}, hidden=(5, 6)))
    assert s.connected_outputs == 2
    assert s.used_inputs == 3
    assert s.effective_connections == 5
    assert s.effective_hidden_nodes == 2


def test_hidden_node_reachable_from_inputs_but_not_leading_to_an_output():
    s = measure(genome({(-1, 5): True, (5, 6): True, (-1, 0): True}, hidden=(5, 6)))
    assert s.effective_hidden_nodes == 0
    assert s.effective_connections == 1


def _config(tmp_path, initial_connection: str) -> neat.Config:
    text = (REPO_ROOT / "configs" / "neat" / "a1.ini").read_text()
    text = re.sub(r"(?m)^initial_connection\s*=.*$", f"initial_connection = {initial_connection}", text)
    path = tmp_path / "test.ini"
    path.write_text(text)
    return load_neat_config(path)


def test_real_full_direct_genome(tmp_path):
    config = _config(tmp_path, "full_direct")
    g = next(iter(neat.Population(config, seed=1).population.values()))
    gc = config.genome_config
    s = genome_structure(g, gc.input_keys, gc.output_keys)
    n_inputs = gc.num_inputs  # 32 since 2026-12-10 (30 from the robot, 2 of the goal task)
    assert n_inputs == 32
    assert s == GenomeStructure(hidden_nodes=0, connections=n_inputs * 12, enabled_connections=n_inputs * 12,
                                effective_hidden_nodes=0, effective_connections=n_inputs * 12,
                                connected_outputs=12, used_inputs=n_inputs)


def test_real_unconnected_genome_after_add_node(tmp_path):
    """add_node disables the split connection and adds a path through a new hidden node."""
    config = _config(tmp_path, "unconnected")
    gc = config.genome_config
    population = neat.Population(config, seed=1)
    g = next(iter(population.population.values()))
    g.add_connection(gc, -1, 0, 0.5, True)
    g.mutate_add_node(gc)
    s = genome_structure(g, gc.input_keys, gc.output_keys)
    assert (s.hidden_nodes, s.connections, s.enabled_connections) == (1, 3, 2)
    assert (s.effective_hidden_nodes, s.effective_connections, s.connected_outputs, s.used_inputs) == (1, 2, 1, 1)


@pytest.mark.parametrize("field", ["connected_outputs", "used_inputs"])
def test_counts_never_exceed_the_pins(tmp_path, field):
    config = _config(tmp_path, "full_direct")
    gc = config.genome_config
    g = next(iter(neat.Population(config, seed=1).population.values()))
    limit = {"connected_outputs": gc.num_outputs, "used_inputs": gc.num_inputs}[field]
    assert getattr(genome_structure(g, gc.input_keys, gc.output_keys), field) == limit
