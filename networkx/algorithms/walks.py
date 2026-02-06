"""Function for computing walks in a graph."""

import networkx as nx
from networkx.utils import py_random_state

__all__ = ["number_of_walks", "unweighted_random_walk", "weighted_random_walk"]


@nx._dispatchable
def number_of_walks(G, walk_length):
    """Returns the number of walks connecting each pair of nodes in `G`

    A *walk* is a sequence of nodes in which each adjacent pair of nodes
    in the sequence is adjacent in the graph. A walk can repeat the same
    edge and go in the opposite direction just as people can walk on a
    set of paths, but standing still is not counted as part of the walk.

    This function only counts the walks with `walk_length` edges. Note that
    the number of nodes in the walk sequence is one more than `walk_length`.
    The number of walks can grow very quickly on a larger graph
    and with a larger walk length.

    Parameters
    ----------
    G : NetworkX graph

    walk_length : int
        A nonnegative integer representing the length of a walk.

    Returns
    -------
    dict
        A dictionary of dictionaries in which outer keys are source
        nodes, inner keys are target nodes, and inner values are the
        number of walks of length `walk_length` connecting those nodes.

    Raises
    ------
    ValueError
        If `walk_length` is negative

    Examples
    --------

    >>> G = nx.Graph([(0, 1), (1, 2)])
    >>> walks = nx.number_of_walks(G, 2)
    >>> walks
    {0: {0: 1, 1: 0, 2: 1}, 1: {0: 0, 1: 2, 2: 0}, 2: {0: 1, 1: 0, 2: 1}}
    >>> total_walks = sum(sum(tgts.values()) for _, tgts in walks.items())

    You can also get the number of walks from a specific source node using the
    returned dictionary. For example, number of walks of length 1 from node 0
    can be found as follows:

    >>> walks = nx.number_of_walks(G, 1)
    >>> walks[0]
    {0: 0, 1: 1, 2: 0}
    >>> sum(walks[0].values())  # walks from 0 of length 1
    1

    Similarly, a target node can also be specified:

    >>> walks[0][1]
    1

    """
    import scipy as sp

    if walk_length < 0:
        raise ValueError(f"`walk_length` cannot be negative: {walk_length}")

    A = nx.adjacency_matrix(G, weight=None)
    power = sp.sparse.linalg.matrix_power(A, walk_length).tocsr()
    result = {
        u: {v: power[u_idx, v_idx].item() for v_idx, v in enumerate(G)}
        for u_idx, u in enumerate(G)
    }
    return result


@py_random_state("seed")
@nx._dispatchable
def unweighted_random_walk(G, source, steps, seed=None):
    """Returns a generator of nodes visited by a random walk on `G`.

    A *random walk* starts at `source` and, at each step, moves uniformly
    at random to one of the current node's neighbors.  The walk terminates
    after `steps` steps or when it reaches a node with no neighbors
    (a dead end), whichever comes first.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node for the walk.

    steps : int
        Number of steps to take.  The generator yields at most
        ``steps + 1`` nodes (including the starting node).

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    generator of nodes
        A generator yielding the nodes visited by the walk, starting
        with `source`.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.
    ValueError
        If `steps` is negative.

    Examples
    --------
    >>> G = nx.star_graph(4)
    >>> list(nx.unweighted_random_walk(G, 0, 3, seed=42))
    [0, ...]

    """
    if source not in G:
        raise nx.NodeNotFound(f"Node {source} is not in G")
    if steps < 0:
        raise ValueError(f"`steps` cannot be negative: {steps}")

    current = source
    yield current
    for _ in range(steps):
        neighbors = list(G.neighbors(current))
        if not neighbors:
            return
        current = seed.choice(neighbors)
        yield current


@py_random_state("seed")
@nx._dispatchable(edge_attrs="weight")
def weighted_random_walk(G, source, steps, weight="weight", seed=None):
    """Returns a generator of nodes visited by a weighted random walk on `G`.

    A *weighted random walk* starts at `source` and, at each step, moves
    to a neighbor chosen with probability proportional to the edge weight.
    Edges missing the `weight` attribute are assumed to have weight 1.
    The walk terminates after `steps` steps or when it reaches a node
    with no neighbors (a dead end), whichever comes first.

    Parameters
    ----------
    G : NetworkX graph

    source : node
        Starting node for the walk.

    steps : int
        Number of steps to take.  The generator yields at most
        ``steps + 1`` nodes (including the starting node).

    weight : string, optional (default="weight")
        The edge attribute key to use as weight.  Edges without this
        attribute are assigned a weight of 1.

    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    generator of nodes
        A generator yielding the nodes visited by the walk, starting
        with `source`.

    Raises
    ------
    NodeNotFound
        If `source` is not in `G`.
    ValueError
        If `steps` is negative.

    Examples
    --------
    >>> G = nx.star_graph(4)
    >>> list(nx.weighted_random_walk(G, 0, 3, seed=42))
    [0, ...]

    """
    if source not in G:
        raise nx.NodeNotFound(f"Node {source} is not in G")
    if steps < 0:
        raise ValueError(f"`steps` cannot be negative: {steps}")

    current = source
    yield current
    for _ in range(steps):
        neighbors = list(G.neighbors(current))
        if not neighbors:
            return
        weights = [G.edges[current, nbr].get(weight, 1) for nbr in neighbors]
        current = seed.choices(neighbors, weights=weights)[0]
        yield current
