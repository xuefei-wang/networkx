"""Unit tests for the :mod:`networkx.algorithms.walks` module."""

import pytest

import networkx as nx

pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_directed():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    num_walks = nx.number_of_walks(G, 3)
    expected = {0: {0: 1, 1: 0, 2: 0}, 1: {0: 0, 1: 1, 2: 0}, 2: {0: 0, 1: 0, 2: 1}}
    assert num_walks == expected


def test_undirected():
    G = nx.cycle_graph(3)
    num_walks = nx.number_of_walks(G, 3)
    expected = {0: {0: 2, 1: 3, 2: 3}, 1: {0: 3, 1: 2, 2: 3}, 2: {0: 3, 1: 3, 2: 2}}
    assert num_walks == expected


def test_non_integer_nodes():
    G = nx.DiGraph([("A", "B"), ("B", "C"), ("C", "A")])
    num_walks = nx.number_of_walks(G, 2)
    expected = {
        "A": {"A": 0, "B": 0, "C": 1},
        "B": {"A": 1, "B": 0, "C": 0},
        "C": {"A": 0, "B": 1, "C": 0},
    }
    assert num_walks == expected


def test_zero_length():
    G = nx.cycle_graph(3)
    num_walks = nx.number_of_walks(G, 0)
    expected = {0: {0: 1, 1: 0, 2: 0}, 1: {0: 0, 1: 1, 2: 0}, 2: {0: 0, 1: 0, 2: 1}}
    assert num_walks == expected


def test_negative_length_exception():
    G = nx.cycle_graph(3)
    with pytest.raises(ValueError):
        nx.number_of_walks(G, -1)


def test_hidden_weight_attr():
    G = nx.cycle_graph(3)
    G.add_edge(1, 2, weight=5)
    num_walks = nx.number_of_walks(G, 3)
    expected = {0: {0: 2, 1: 3, 2: 3}, 1: {0: 3, 1: 2, 2: 3}, 2: {0: 3, 1: 3, 2: 2}}
    assert num_walks == expected


# --- Tests for unweighted_random_walk ---


def test_unweighted_random_walk_path_validity():
    G = nx.karate_club_graph()
    walk = list(nx.unweighted_random_walk(G, 0, 10, seed=42))
    for u, v in zip(walk[:-1], walk[1:]):
        assert G.has_edge(u, v)


def test_unweighted_random_walk_length():
    G = nx.cycle_graph(5)
    walk = list(nx.unweighted_random_walk(G, 0, 7, seed=42))
    assert len(walk) == 8  # steps + 1


def test_unweighted_random_walk_dead_end():
    G = nx.Graph()
    G.add_node(0)
    G.add_edge(1, 2)
    walk = list(nx.unweighted_random_walk(G, 0, 5, seed=42))
    assert walk == [0]


def test_unweighted_random_walk_source_not_in_graph():
    G = nx.path_graph(3)
    with pytest.raises(nx.NodeNotFound):
        list(nx.unweighted_random_walk(G, 99, 5))


def test_unweighted_random_walk_negative_steps():
    G = nx.path_graph(3)
    with pytest.raises(ValueError):
        list(nx.unweighted_random_walk(G, 0, -1))


def test_unweighted_random_walk_zero_steps():
    G = nx.path_graph(3)
    walk = list(nx.unweighted_random_walk(G, 1, 0, seed=42))
    assert walk == [1]


def test_unweighted_random_walk_directed():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 2)])
    # Node 2 has no outgoing edges, walk should stop there
    walk = list(nx.unweighted_random_walk(G, 0, 10, seed=42))
    # Walk must end at node 2 (dead end) or use only outgoing edges
    for u, v in zip(walk[:-1], walk[1:]):
        assert G.has_edge(u, v)
    # The last node should be 2 since it's the only dead end
    assert walk[-1] == 2


# --- Tests for weighted_random_walk ---


def test_weighted_random_walk_path_validity():
    G = nx.karate_club_graph()
    walk = list(nx.weighted_random_walk(G, 0, 10, seed=42))
    for u, v in zip(walk[:-1], walk[1:]):
        assert G.has_edge(u, v)


def test_weighted_random_walk_respects_weights():
    # Node 0 connected to node 1 (weight=1000) and node 2 (weight=1).
    # With such extreme weights, the walk should almost always go to node 1.
    G = nx.Graph()
    G.add_edge(0, 1, weight=1000)
    G.add_edge(0, 2, weight=1)
    visits = {1: 0, 2: 0}
    for _ in range(100):
        walk = list(nx.weighted_random_walk(G, 0, 1, seed=_))
        visits[walk[1]] += 1
    assert visits[1] > 90  # node 1 should be chosen overwhelmingly


def test_weighted_random_walk_default_weight():
    # Edges without the weight attribute should default to 1.
    G = nx.Graph()
    G.add_edge(0, 1)  # no weight attribute
    G.add_edge(0, 2)  # no weight attribute
    walk = list(nx.weighted_random_walk(G, 0, 1, seed=42))
    assert len(walk) == 2
    assert walk[1] in (1, 2)


def test_weighted_random_walk_dead_end():
    G = nx.Graph()
    G.add_node(0)
    walk = list(nx.weighted_random_walk(G, 0, 5, seed=42))
    assert walk == [0]


def test_weighted_random_walk_source_not_in_graph():
    G = nx.path_graph(3)
    with pytest.raises(nx.NodeNotFound):
        list(nx.weighted_random_walk(G, 99, 5))
