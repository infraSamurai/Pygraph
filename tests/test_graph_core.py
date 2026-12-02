"""Comprehensive correctness tests for Backend/graph_core.py (Issues #1, #2, #4, #6)."""

import os
import random
import sys
from itertools import combinations

import networkx as nx
import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from graph_core import (  # noqa: E402
    DEFAULT_COLOR,
    deserialize_graph,
    find_edge_at,
    find_maximum_clique,
    find_maximum_independent_set,
    find_maximum_matching,
    find_minimum_vertex_cover,
    find_node_at,
    point_to_segment_distance,
    serialize_graph,
)


def _assert_valid_matching(G: nx.Graph, M: nx.Graph) -> None:
    for u, v in M.edges():
        assert u != v, f"Self-loop {(u, v)} in matching"
        assert G.has_edge(u, v), f"Matched edge {(u, v)} not in G"
    for node, deg in M.degree():
        assert deg <= 1, f"Vertex {node} has degree {deg} > 1 in matching"


def _exact_max_clique_size(G: nx.Graph) -> int:
    if G.number_of_nodes() == 0:
        return 0
    simple = G.copy()
    simple.remove_edges_from(list(nx.selfloop_edges(simple)))
    return max(len(c) for c in nx.find_cliques(simple))


# ---------------------------------------------------------------------------
# Issue #1: Exact Maximum Matching (Edmonds' Blossom)
# ---------------------------------------------------------------------------

def test_matching_atlas_all_graphs():
    """Verify exact optimality and validity across all 1,252 Graph Atlas graphs (n <= 7)."""
    tested = 0
    for G in nx.graph_atlas_g():
        if G.number_of_nodes() == 0:
            continue
        tested += 1
        M = find_maximum_matching(G)
        _assert_valid_matching(G, M)
        expected = len(nx.max_weight_matching(G, maxcardinality=True))
        assert M.number_of_edges() == expected, f"Suboptimal matching on {G.name}"
    assert tested == 1252


def test_matching_regression_g107_and_g437_int_and_tuple_nodes():
    """Explicit regressions for G107 (prior RecursionError) and G437 (prior degree-2 vertex)."""
    cases = [
        ("G107", 6, [(0, 1), (0, 2), (0, 3), (0, 5), (1, 2), (1, 3), (2, 3)], 2),
        ("G437", 7, [(0, 1), (0, 5), (0, 6), (1, 2), (1, 5), (2, 3), (3, 4), (4, 5)], 3),
    ]
    rng = random.Random(123)
    for name, n, edges, expected in cases:
        G_int = nx.Graph()
        G_int.add_nodes_from(range(n))
        G_int.add_edges_from(edges)
        M_int = find_maximum_matching(G_int)
        _assert_valid_matching(G_int, M_int)
        assert M_int.number_of_edges() == expected, name

        for _ in range(25):
            coords = [(rng.randint(10, 1000), rng.randint(10, 1000)) for _ in range(n)]
            if len(set(coords)) < n:
                continue
            G_tup = nx.Graph()
            G_tup.add_nodes_from(coords)
            for u, v in edges:
                G_tup.add_edge(coords[u], coords[v])
            M_tup = find_maximum_matching(G_tup)
            _assert_valid_matching(G_tup, M_tup)
            assert M_tup.number_of_edges() == expected, f"{name} tuple layout"


def test_matching_random_and_special_graphs():
    """Verify exact optimality on random graphs, nested blossoms, Petersen, self-loops, empty."""
    # Empty & single node
    assert find_maximum_matching(nx.Graph()).number_of_edges() == 0
    assert find_maximum_matching(nx.empty_graph(1)).number_of_edges() == 0

    # Self-loop only & self-loop + regular edge
    G_sl = nx.Graph([(0, 0), (1, 2), (2, 2)])
    M_sl = find_maximum_matching(G_sl)
    _assert_valid_matching(G_sl, M_sl)
    assert M_sl.number_of_edges() == 1

    # Petersen graph (10 vertices, perfect matching of size 5)
    G_pet = nx.petersen_graph()
    M_pet = find_maximum_matching(G_pet)
    _assert_valid_matching(G_pet, M_pet)
    assert M_pet.number_of_edges() == 5

    # Nested blossoms
    G_nested = nx.Graph([
        (0, 1), (1, 2), (2, 0),
        (2, 3), (3, 4), (4, 5), (5, 6), (6, 3),
        (5, 7), (7, 8), (8, 5), (8, 9),
    ])
    M_nested = find_maximum_matching(G_nested)
    _assert_valid_matching(G_nested, M_nested)
    assert M_nested.number_of_edges() == len(nx.max_weight_matching(G_nested, maxcardinality=True))

    # Large path (tests iterative outer loop beyond small sizes)
    G_path = nx.path_graph(120)
    M_path = find_maximum_matching(G_path)
    _assert_valid_matching(G_path, M_path)
    assert M_path.number_of_edges() == 60

    # 200 random Erdős-Rényi graphs (n = 8..20)
    rng = random.Random(2026)
    for trial in range(200):
        n = rng.randint(8, 20)
        p = rng.uniform(0.15, 0.55)
        G = nx.erdos_renyi_graph(n, p, seed=3000 + trial)
        M = find_maximum_matching(G)
        _assert_valid_matching(G, M)
        expected = len(nx.max_weight_matching(G, maxcardinality=True))
        assert M.number_of_edges() == expected


# ---------------------------------------------------------------------------
# Issue #2: Exact Maximum Clique, Maximum Independent Set, Minimum Vertex Cover
# ---------------------------------------------------------------------------

def test_np_solvers_atlas_all_graphs():
    """Verify exact optimality of Clique, MIS, and MVC across all 1,252 Graph Atlas graphs."""
    for G in nx.graph_atlas_g():
        if G.number_of_nodes() == 0:
            continue
        clique = find_maximum_clique(G)
        for u, v in combinations(clique, 2):
            assert G.has_edge(u, v)
        assert len(clique) == _exact_max_clique_size(G)

        mis = find_maximum_independent_set(G)
        for u, v in combinations(mis, 2):
            assert not G.has_edge(u, v)
        expected_mis = _exact_max_clique_size(nx.complement(G))
        assert len(mis) == expected_mis

        mvc = find_minimum_vertex_cover(G)
        for u, v in G.edges():
            assert u in mvc or v in mvc
        assert len(mvc) == G.number_of_nodes() - expected_mis
        assert len(mis) + len(mvc) == G.number_of_nodes()


def test_np_solvers_counterexamples_and_author_demo_graph():
    """Explicit regressions for G15, G31 (P5), and the repo's 9-node notebook demo graph."""
    # G15 (paw graph): max clique size is 3
    G15 = nx.Graph([(0, 3), (1, 2), (1, 3), (2, 3)])
    assert find_maximum_clique(G15) == {1, 2, 3}

    # G31 (path P5): MIS size 3, MVC size 2
    P5 = nx.Graph([(4, 0), (0, 1), (1, 2), (2, 3)])
    assert len(find_maximum_independent_set(P5)) == 3
    assert len(find_minimum_vertex_cover(P5)) == 2

    # Author's 9-node, 10-edge demo graph from original BackendFile.ipynb
    demo_nodes = [
        (230, 187), (282, 451), (678, 551), (729, 288),
        (486, 382), (1074, 493), (956, 669), (1017, 327), (1282, 405),
    ]
    demo_edges = [
        ((230, 187), (486, 382)),
        ((282, 451), (486, 382)),
        ((678, 551), (486, 382)),
        ((678, 551), (729, 288)),
        ((678, 551), (1074, 493)),
        ((678, 551), (956, 669)),
        ((729, 288), (486, 382)),
        ((729, 288), (1074, 493)),
        ((729, 288), (1017, 327)),
        ((1017, 327), (1282, 405)),
    ]
    G_demo = nx.Graph()
    G_demo.add_nodes_from(demo_nodes)
    G_demo.add_edges_from(demo_edges)

    assert len(find_maximum_clique(G_demo)) == 3
    assert len(find_maximum_independent_set(G_demo)) == 5
    assert len(find_minimum_vertex_cover(G_demo)) == 4
    assert find_maximum_matching(G_demo).number_of_edges() == 4


def test_np_solvers_empty_and_self_loops():
    """Empty graphs return empty sets; self-looped vertices are excluded from MIS and included in MVC."""
    empty = nx.Graph()
    assert find_maximum_clique(empty) == set()
    assert find_maximum_independent_set(empty) == set()
    assert find_minimum_vertex_cover(empty) == set()

    G_sl = nx.Graph()
    G_sl.add_nodes_from([0, 1, 2])
    G_sl.add_edges_from([(0, 0), (1, 2)])
    mis = find_maximum_independent_set(G_sl)
    mvc = find_minimum_vertex_cover(G_sl)
    assert 0 not in mis
    assert len(mis) == 1
    assert 0 in mvc
    assert len(mvc) == 2
    for u, v in G_sl.edges():
        assert u in mvc or v in mvc


# ---------------------------------------------------------------------------
# Issue #4: Geometry & Hit-Testing
# ---------------------------------------------------------------------------

def test_edge_hit_testing_vertical_short_and_long():
    nodes = [
        {"id": 0, "x": 100, "y": 100, "color": DEFAULT_COLOR},
        {"id": 1, "x": 100, "y": 300, "color": DEFAULT_COLOR},  # vertical with 0
        {"id": 2, "x": 120, "y": 100, "color": DEFAULT_COLOR},  # short 20px horizontal with 0
        {"id": 3, "x": 1300, "y": 400, "color": DEFAULT_COLOR},
        {"id": 4, "x": 100, "y": 400, "color": DEFAULT_COLOR},  # long 1200px horizontal with 3
    ]
    nodes_by_id = {n["id"]: n for n in nodes}
    edges = [
        {"u": 0, "v": 1, "color": DEFAULT_COLOR},  # vertical
        {"u": 0, "v": 2, "color": DEFAULT_COLOR},  # short (20px)
        {"u": 3, "v": 4, "color": DEFAULT_COLOR},  # long (1200px)
    ]

    # Vertical edge midpoint hits accurately
    assert point_to_segment_distance(100, 200, 100, 100, 100, 300) == pytest.approx(0.0)
    assert find_edge_at(nodes_by_id, edges, 100, 200) == 0
    assert find_edge_at(nodes_by_id, edges, 105, 200) == 0

    # Short 20px edge must NOT hit 45px away (old code hit!)
    assert find_edge_at(nodes_by_id, edges, 110, 145) is None

    # Long 1200px edge MUST hit 3px off-center (old code missed at 1px!)
    assert find_edge_at(nodes_by_id, edges, 700, 403) == 2

    # Node hit returns closest node
    assert find_node_at(nodes, 102, 103, radius=10) == 0
    assert find_node_at(nodes, 500, 500, radius=10) is None


# ---------------------------------------------------------------------------
# Issue #6: File Serialization & Deserialization
# ---------------------------------------------------------------------------

def test_serialize_and_deserialize_roundtrip():
    nodes = [
        {"id": 0, "x": 100, "y": 150, "color": "#ff0000"},
        {"id": 1, "x": 250, "y": 150, "color": "#00ff00"},
        {"id": 2, "x": 100, "y": 300, "color": "#0000ff"},
    ]
    edges = [
        {"u": 0, "v": 1, "color": "#112233"},
        {"u": 0, "v": 2, "color": "#445566"},
    ]
    text = serialize_graph(nodes, edges)
    loaded_nodes, loaded_edges = deserialize_graph(text)

    assert len(loaded_nodes) == 3
    assert len(loaded_edges) == 2
    assert [(n["x"], n["y"], n["color"]) for n in loaded_nodes] == [
        (100, 150, "#ff0000"),
        (250, 150, "#00ff00"),
        (100, 300, "#0000ff"),
    ]
    assert loaded_edges == edges


def test_deserialize_colorless_format_and_malformed_lines():
    colorless = """
    819 , 816
    493 , 809

    *************************************
    819 , 816 , 493 , 809
    819 , 816 , 819 , 816
    493 , 809 , 819 , 816
    """
    nodes, edges = deserialize_graph(colorless)
    assert len(nodes) == 2
    # Self-loop ignored and duplicate reversed edge deduplicated
    assert len(edges) == 1
    assert nodes[0]["color"] == DEFAULT_COLOR

    with pytest.raises(ValueError, match="Line 2"):
        deserialize_graph("100,200\nbad_vertex_line\n")

    with pytest.raises(ValueError, match="Line 3"):
        deserialize_graph("100,200\n***\n100,200,bad\n")
