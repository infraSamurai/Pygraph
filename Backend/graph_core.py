"""Core graph algorithms, geometry helpers, and file serialization for Pygraph.

Pure-Python / NetworkX module with no GUI dependencies so every algorithm and
helper can be verified independently.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx

DEFAULT_COLOR = "#1e293b"
SEPARATOR_PREFIX = "*"


# ---------------------------------------------------------------------------
# Exact Maximum Matching (Edmonds' Blossom Algorithm)
# ---------------------------------------------------------------------------

def dist_to_root(point, root, graph: nx.Graph) -> int:
    """Return the shortest-path edge distance from ``point`` to ``root`` in ``graph``."""
    return int(nx.shortest_path_length(graph, source=point, target=root))


def _lift_from_base_to_neighbor(
    graph: nx.Graph,
    based_blossom: Sequence,
    neighbor,
) -> List:
    """Return an even-length alternating path inside ``based_blossom``.

    The path starts at ``based_blossom[0]`` (the base) with an unmatched edge
    and ends at a blossom vertex adjacent to ``neighbor`` in ``graph`` via a
    matched edge (or returns ``[base]`` if ``base`` itself is adjacent to
    ``neighbor``).
    """
    base = based_blossom[0]
    if graph.has_edge(base, neighbor):
        return [base]

    for i in range(1, len(based_blossom) - 1):
        if graph.has_edge(based_blossom[i], neighbor):
            if i % 2 == 0:
                return list(based_blossom[: i + 1])
            return list(reversed(based_blossom[i:]))

    raise RuntimeError(
        f"Contracted blossom has no edge connecting to stem neighbor {neighbor!r}"
    )


def finding_aug_path(G: nx.Graph, M: nx.Graph) -> List:
    """Find an M-augmenting path in simple undirected graph ``G``, or ``[]`` if none exists."""
    forest: List[nx.Graph] = []
    node_to_tree: Dict = {}
    forest_nodes: List = []

    exposed_vertices = [v for v in G.nodes() if v not in M or M.degree(v) == 0]
    for idx, v in enumerate(exposed_vertices):
        tree = nx.Graph()
        tree.add_node(v)
        forest.append(tree)
        forest_nodes.append(v)
        node_to_tree[v] = (idx, v)

    for v in forest_nodes:
        tree_num_v, root_v = node_to_tree[v]
        for w in G.neighbors(v):
            if w == v or M.has_edge(v, w):
                continue

            if w not in node_to_tree:
                # w must be matched in M (all exposed vertices are already tree roots).
                x = next(iter(M.neighbors(w)))
                forest[tree_num_v].add_edge(v, w)
                forest[tree_num_v].add_edge(w, x)
                node_to_tree[w] = (tree_num_v, root_v)
                node_to_tree[x] = (tree_num_v, root_v)
                forest_nodes.append(x)
                continue

            tree_num_w, root_w = node_to_tree[w]
            if dist_to_root(w, root_w, forest[tree_num_w]) % 2 != 0:
                continue

            if tree_num_v != tree_num_w:
                path_in_v = nx.shortest_path(forest[tree_num_v], source=root_v, target=v)
                path_in_w = nx.shortest_path(forest[tree_num_w], source=w, target=root_w)
                return path_in_v + path_in_w

            # Same tree, even-to-even edge: contract blossom and recurse.
            blossom_nodes = nx.shortest_path(forest[tree_num_w], source=v, target=w)
            blossom_set = set(blossom_nodes)

            # Identify the unique base of the blossom: either exposed or matched outside the blossom.
            base = None
            for node in blossom_nodes:
                if node not in M or M.degree(node) == 0:
                    base = node
                    break
                mate = next(iter(M.neighbors(node)))
                if mate not in blossom_set:
                    base = node
                    break
            if base is None:
                raise RuntimeError("Could not identify base of odd-cycle blossom")

            supernode = base
            contracted_G = nx.Graph()
            for u in G.nodes():
                contracted_G.add_node(supernode if u in blossom_set else u)
            for u, u2 in G.edges():
                cu = supernode if u in blossom_set else u
                cu2 = supernode if u2 in blossom_set else u2
                if cu != cu2:
                    contracted_G.add_edge(cu, cu2)

            contracted_M = nx.Graph()
            for u, u2 in M.edges():
                cu = supernode if u in blossom_set else u
                cu2 = supernode if u2 in blossom_set else u2
                if cu != cu2:
                    contracted_M.add_edge(cu, cu2)

            aug_path = finding_aug_path(contracted_G, contracted_M)
            if supernode not in aug_path:
                return aug_path

            # Lift contracted supernode back into the original blossom.
            base_idx = blossom_nodes.index(base)
            based_blossom = (
                blossom_nodes[base_idx:] + blossom_nodes[:base_idx] + [base]
            )

            pos = aug_path.index(supernode)
            left_stem = aug_path[:pos]
            right_stem = aug_path[pos + 1 :]

            if not left_stem:
                lifted = _lift_from_base_to_neighbor(G, based_blossom, right_stem[0])
                return lifted + right_stem
            if not right_stem:
                lifted = list(
                    reversed(_lift_from_base_to_neighbor(G, based_blossom, left_stem[-1]))
                )
                return left_stem + lifted
            if M.has_edge(base, left_stem[-1]):
                lifted = _lift_from_base_to_neighbor(G, based_blossom, right_stem[0])
                return left_stem + lifted + right_stem
            lifted = list(
                reversed(_lift_from_base_to_neighbor(G, based_blossom, left_stem[-1]))
            )
            return left_stem + lifted + right_stem

    return []


def find_maximum_matching(G: nx.Graph, M: Optional[nx.Graph] = None) -> nx.Graph:
    """Compute an exact maximum-cardinality matching of ``G`` using Edmonds' Blossom algorithm.

    Self-loops in ``G`` are ignored because a vertex cannot be matched to itself.
    """
    work_G = G.copy()
    work_G.remove_edges_from(list(nx.selfloop_edges(work_G)))

    matching = nx.Graph() if M is None else M.copy()
    matching.remove_edges_from(list(nx.selfloop_edges(matching)))

    while True:
        path = finding_aug_path(work_G, matching)
        if not path:
            return matching
        # Remove old matched edges along path first, then add new matched edges.
        for i in range(1, len(path) - 1, 2):
            matching.remove_edge(path[i], path[i + 1])
        for i in range(0, len(path) - 1, 2):
            matching.add_edge(path[i], path[i + 1])


# ---------------------------------------------------------------------------
# Exact NP-Complete Optimization Solvers (for small graphs)
# ---------------------------------------------------------------------------

def find_maximum_clique(G: nx.Graph) -> Set:
    """Return an exact maximum clique of ``G`` using Bron-Kerbosch (``nx.find_cliques``)."""
    if G is None:
        raise ValueError("Expected NetworkX graph!")
    if G.number_of_nodes() == 0:
        return set()

    work_G = G.copy()
    work_G.remove_edges_from(list(nx.selfloop_edges(work_G)))
    return set(max(nx.find_cliques(work_G), key=len))


def find_maximum_independent_set(G: nx.Graph) -> Set:
    """Return an exact maximum independent set of ``G``.

    Vertices carrying self-loops cannot belong to any independent set and are excluded.
    """
    if G is None:
        raise ValueError("Expected NetworkX graph!")
    if G.number_of_nodes() == 0:
        return set()

    selfloop_nodes = {u for u, _ in nx.selfloop_edges(G)}
    eligible = [u for u in G.nodes() if u not in selfloop_nodes]
    if not eligible:
        return set()

    comp = nx.complement(G.subgraph(eligible))
    return find_maximum_clique(comp)


def find_minimum_vertex_cover(G: nx.Graph) -> Set:
    """Return an exact minimum vertex cover of ``G`` via Gallai's identity (V \\ MIS)."""
    if G is None:
        raise ValueError("Expected NetworkX graph!")
    if G.number_of_nodes() == 0:
        return set()

    mis = find_maximum_independent_set(G)
    return set(G.nodes()) - mis


# ---------------------------------------------------------------------------
# Geometry & Hit-Testing Helpers
# ---------------------------------------------------------------------------

def point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    """Return the exact Euclidean distance from point ``(px, py)`` to segment ``(x1, y1)-(x2, y2)``."""
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0.0:
        return math.hypot(px - x1, py - y1)

    t = ((px - x1) * dx + (py - y1) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def find_node_at(
    nodes: Sequence[Dict], x: float, y: float, radius: float = 10.0
) -> Optional[int]:
    """Return the ``id`` of the closest node within ``radius`` pixels of ``(x, y)``, or ``None``."""
    best_id: Optional[int] = None
    best_dist = radius
    for node in nodes:
        d = math.hypot(x - node["x"], y - node["y"])
        if d <= best_dist:
            best_dist = d
            best_id = node["id"]
    return best_id


def find_edge_at(
    nodes_by_id: Dict[int, Dict],
    edges: Sequence[Dict],
    x: float,
    y: float,
    tolerance: float = 8.0,
) -> Optional[int]:
    """Return the index in ``edges`` of the closest edge within ``tolerance`` pixels of ``(x, y)``."""
    best_idx: Optional[int] = None
    best_dist = tolerance
    for idx, edge in enumerate(edges):
        u = nodes_by_id.get(edge["u"])
        v = nodes_by_id.get(edge["v"])
        if u is None or v is None:
            continue
        d = point_to_segment_distance(x, y, u["x"], u["y"], v["x"], v["y"])
        if d <= best_dist:
            best_dist = d
            best_idx = idx
    return best_idx


# ---------------------------------------------------------------------------
# File Serialization / Deserialization
# ---------------------------------------------------------------------------

def serialize_graph(nodes: Sequence[Dict], edges: Sequence[Dict]) -> str:
    """Serialize nodes and edges into Pygraph's ``.txt`` format."""
    nodes_by_id = {n["id"]: n for n in nodes}
    lines: List[str] = []
    for n in nodes:
        lines.append(f"{int(n['x'])},{int(n['y'])},{n['color']}")
    lines.append("***********************")
    for e in edges:
        u = nodes_by_id.get(e["u"])
        v = nodes_by_id.get(e["v"])
        if u is None or v is None:
            continue
        lines.append(
            f"{int(u['x'])},{int(u['y'])},{int(v['x'])},{int(v['y'])},{e['color']}"
        )
    return "\n".join(lines) + "\n"


def deserialize_graph(
    text: str,
    default_node_color: str = DEFAULT_COLOR,
    default_edge_color: str = DEFAULT_COLOR,
) -> Tuple[List[Dict], List[Dict]]:
    """Parse a Pygraph ``.txt`` file into ``(nodes, edges)`` using unique vertex IDs.

    Supports both:
    - 3-column vertices (``x,y,color``) / 5-column edges (``x1,y1,x2,y2,color``)
    - 2-column vertices (``x,y``) / 4-column edges (``x1,y1,x2,y2``)

    Raises ``ValueError`` with line numbers on malformed input.
    """
    nodes: List[Dict] = []
    edges: List[Dict] = []
    coord_to_id: Dict[Tuple[int, int], int] = {}
    seen_edges: Set[Tuple[int, int]] = set()
    next_id = 0
    parsing_vertices = True

    def get_or_create_node(x: int, y: int, color: str) -> int:
        nonlocal next_id
        key = (x, y)
        if key in coord_to_id:
            return coord_to_id[key]
        node_id = next_id
        next_id += 1
        nodes.append({"id": node_id, "x": x, "y": y, "color": color})
        coord_to_id[key] = node_id
        return node_id

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(SEPARATOR_PREFIX):
            parsing_vertices = False
            continue

        parts = [p.strip() for p in line.split(",")]
        if parsing_vertices:
            if len(parts) not in (2, 3):
                raise ValueError(
                    f"Line {line_no}: expected 'x,y' or 'x,y,color', got {raw_line!r}"
                )
            try:
                x, y = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"Line {line_no}: invalid vertex coordinates in {raw_line!r}"
                ) from exc
            color = parts[2] if len(parts) == 3 and parts[2] else default_node_color
            get_or_create_node(x, y, color)
        else:
            if len(parts) not in (4, 5):
                raise ValueError(
                    f"Line {line_no}: expected 'x1,y1,x2,y2' or 'x1,y1,x2,y2,color', got {raw_line!r}"
                )
            try:
                x1, y1, x2, y2 = (
                    int(parts[0]),
                    int(parts[1]),
                    int(parts[2]),
                    int(parts[3]),
                )
            except ValueError as exc:
                raise ValueError(
                    f"Line {line_no}: invalid edge coordinates in {raw_line!r}"
                ) from exc
            color = parts[4] if len(parts) == 5 and parts[4] else default_edge_color
            u_id = get_or_create_node(x1, y1, default_node_color)
            v_id = get_or_create_node(x2, y2, default_node_color)
            if u_id == v_id:
                continue  # Ignore self-loops
            edge_key = (min(u_id, v_id), max(u_id, v_id))
            if edge_key in seen_edges:
                continue  # Ignore duplicate edges
            seen_edges.add(edge_key)
            edges.append({"u": u_id, "v": v_id, "color": color})

    return nodes, edges
