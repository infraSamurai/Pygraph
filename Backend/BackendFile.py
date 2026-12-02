#!/usr/bin/env python3
# coding: utf-8
"""Pygraph: Interactive graph editor and exact solver for Maximum Matching,
Maximum Clique, Maximum Independent Set, and Minimum Vertex Cover.
"""

import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import networkx as nx
from PyQt5 import QtCore, QtGui, QtWidgets, uic
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QPainter, QPen
from PyQt5.QtWidgets import QColorDialog, QFileDialog, QMessageBox

# Ensure sibling graph_core module is importable regardless of working directory.
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
_SUB_BACKEND = os.path.join(os.getcwd(), "Backend")
if os.path.isdir(_SUB_BACKEND) and _SUB_BACKEND not in sys.path:
    sys.path.insert(0, _SUB_BACKEND)

from graph_core import (  # noqa: E402
    DEFAULT_COLOR,
    deserialize_graph,
    dist_to_root,
    find_edge_at,
    find_maximum_clique,
    find_maximum_independent_set,
    find_maximum_matching,
    find_minimum_vertex_cover,
    find_node_at,
    finding_aug_path,
    serialize_graph,
)

COLOR_HIGHLIGHT_NODE = "#dc2626"   # Red: nodes in solution (matched / clique / MIS / MVC)
COLOR_EXPOSED_NODE = "#16a34a"     # Green: non-solution / exposed nodes
COLOR_NEUTRAL_NODE = "#94a3b8"     # Slate: neutral nodes
COLOR_HIGHLIGHT_EDGE = "#2563eb"   # Blue: edges in solution (matching / clique)
COLOR_NEUTRAL_EDGE = "#cbd5e1"     # Light gray: non-solution edges (visible on white canvas)
COLOR_NODE_BORDER = "#0f172a"      # Dark outline so light-colored nodes stay legible

NODE_RADIUS = 7
NODE_HIT_RADIUS = 10.0
EDGE_HIT_TOLERANCE = 8.0
CLICK_MOVE_TOLERANCE = 5.0
MIN_NODE_SPACING = 10.0


def resolve_ui_file() -> str:
    """Locate ``Frontend/GraphGUI.ui`` reliably from any working directory."""
    candidates: List[str] = []
    if "__file__" in globals():
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.extend([
            os.path.join(backend_dir, "..", "Frontend", "GraphGUI.ui"),
            os.path.join(backend_dir, "GraphGUI.ui"),
        ])
    cwd = os.getcwd()
    candidates.extend([
        os.path.join(cwd, "Frontend", "GraphGUI.ui"),
        os.path.join(cwd, "..", "Frontend", "GraphGUI.ui"),
        os.path.join(cwd, "GraphGUI.ui"),
    ])
    for candidate in candidates:
        norm = os.path.normpath(candidate)
        if os.path.isfile(norm):
            return norm
    raise FileNotFoundError(
        "Could not locate GraphGUI.ui. Searched: " + ", ".join(candidates)
    )


qtcreator_file = resolve_ui_file()
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


class MyWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)

        # Graph state: vertices are keyed by unique integer IDs so duplicate/moved
        # coordinates never alias distinct nodes or corrupt incident edges.
        self.nodes: List[Dict] = []
        self.edges_data: List[Dict] = []
        self._next_node_id: int = 0

        # Active interaction state
        self.mode: Optional[str] = None
        self.pencolor: str = DEFAULT_COLOR
        self.pencolorchange: str = DEFAULT_COLOR
        self.folder: str = os.getcwd()
        self._press_pos: Optional[Tuple[int, int]] = None
        self._moving_node_id: Optional[int] = None

        # Ensure top-left pixmap alignment and prevent setPixmap() from driving layout growth.
        self.label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )

        # Menu actions
        self.actionNew.triggered.connect(self.blankscreen)
        self.actionOpen.triggered.connect(self.opengraph)
        self.actionSave_File.triggered.connect(self.savegraph)
        self.actionAdd_Node.triggered.connect(self.addnode)
        self.actionAdd_Edge.triggered.connect(self.addedge)
        self.actionDelete_Node.triggered.connect(self.deletenode)
        self.actionDelete_Edge.triggered.connect(self.deleteedge)
        self.actionMove_Node.triggered.connect(self.movenode)
        self.actionSet_Pen_Color.triggered.connect(self.showColorMenu)
        self.actionChange_Node_Color.triggered.connect(self.changeNodeColor)
        self.actionChange_Edge_Color.triggered.connect(self.changeEdgeColor)
        self.actionFind_Maximal_Matching.triggered.connect(self.Maximum_Edge_Matching)
        self.actionMaximum_Matching.triggered.connect(self.Maximum_Edge_Matching)
        self.actionMaximum_Clique.triggered.connect(self.Max_Clique)
        self.actionMaximum_Vertex_Cover.triggered.connect(self.Max_Vertex_Cover)
        self.actionMaximum_Independent_Set.triggered.connect(self.Max_Independent_Set)

        # Toolbar buttons
        self.Add_Vertex.clicked.connect(self.addnode)
        self.AddEdge.clicked.connect(self.addedge)
        self.DelNode.clicked.connect(self.deletenode)
        self.DelEdge.clicked.connect(self.deleteedge)
        self.move.clicked.connect(self.movenode)
        self.changecolor.clicked.connect(self.showColorMenu)
        self.changeNodeCol.clicked.connect(self.changeNodeColor)
        self.changeEdgeCol.clicked.connect(self.changeEdgeColor)
        self.maxMatch.clicked.connect(self.Maximum_Edge_Matching)

        self.initUI()

    # ------------------------------------------------------------------
    # Graph helpers & backward-compatible algorithm entry points
    # ------------------------------------------------------------------

    def _nodes_by_id(self) -> Dict[int, Dict]:
        return {n["id"]: n for n in self.nodes}

    def build_nx_graph(self) -> nx.Graph:
        """Build an undirected NetworkX graph keyed by unique node IDs."""
        G = nx.Graph()
        for node in self.nodes:
            G.add_node(node["id"], pos=(node["x"], node["y"]))
        for edge in self.edges_data:
            if edge["u"] != edge["v"]:
                G.add_edge(edge["u"], edge["v"])
        return G

    def find_maximum_matching(self, G: nx.Graph, M: Optional[nx.Graph] = None) -> nx.Graph:
        return find_maximum_matching(G, M)

    def finding_aug_path(self, G: nx.Graph, M: nx.Graph):
        return finding_aug_path(G, M)

    def dist_to_root(self, point, root, graph: nx.Graph) -> int:
        return dist_to_root(point, root, graph)

    def max_clique(self, G: nx.Graph):
        return find_maximum_clique(G)

    def max_independent_set(self, G: nx.Graph):
        return find_maximum_independent_set(G)

    def min_vertex_cover(self, G: nx.Graph):
        return find_minimum_vertex_cover(G)

    # ------------------------------------------------------------------
    # Mode selection
    # ------------------------------------------------------------------

    def _set_mode(self, mode: Optional[str], status_msg: str = "") -> None:
        self.mode = mode
        self._press_pos = None
        self._moving_node_id = None
        if status_msg:
            self.statusbar.showMessage(status_msg)

    def addnode(self):
        self._set_mode("add_node", "Mode: Add Node (click on canvas)")

    def addedge(self):
        self._set_mode("add_edge", "Mode: Add Edge (drag from one node to another)")

    def deletenode(self):
        self._set_mode("delete_node", "Mode: Delete Node (click a node)")

    def deleteedge(self):
        self._set_mode("delete_edge", "Mode: Delete Edge (click an edge)")

    def movenode(self):
        self._set_mode("move_node", "Mode: Move Node (drag a node to a new position)")

    def showColorMenu(self):
        col = QColorDialog.getColor(QColor(self.pencolor), self, "Select Pen Color")
        if col.isValid():
            self.pencolor = col.name()
            self.statusbar.showMessage(f"Pen color set to {self.pencolor}")

    def changeNodeColor(self):
        col = QColorDialog.getColor(
            QColor(self.pencolorchange), self, "Select Node Color"
        )
        if col.isValid():
            self.pencolorchange = col.name()
            self._set_mode(
                "change_node_color",
                f"Mode: Change Node Color ({self.pencolorchange}) — click a node",
            )

    def changeEdgeColor(self):
        col = QColorDialog.getColor(
            QColor(self.pencolorchange), self, "Select Edge Color"
        )
        if col.isValid():
            self.pencolorchange = col.name()
            self._set_mode(
                "change_edge_color",
                f"Mode: Change Edge Color ({self.pencolorchange}) — click an edge",
            )

    # ------------------------------------------------------------------
    # Graph Optimization Tools (exact solvers)
    # ------------------------------------------------------------------

    def Maximum_Edge_Matching(self):
        self._set_mode(None)
        G = self.build_nx_graph()
        M = find_maximum_matching(G)

        matched_nodes = {n for n in M.nodes() if M.degree(n) > 0}
        matched_edges = {(min(u, v), max(u, v)) for u, v in M.edges()}

        for node in self.nodes:
            node["color"] = (
                COLOR_HIGHLIGHT_NODE
                if node["id"] in matched_nodes
                else COLOR_EXPOSED_NODE
            )
        for edge in self.edges_data:
            key = (min(edge["u"], edge["v"]), max(edge["u"], edge["v"]))
            edge["color"] = (
                COLOR_HIGHLIGHT_EDGE if key in matched_edges else COLOR_NEUTRAL_EDGE
            )

        self.statusbar.showMessage(
            f"Maximum Matching: {len(matched_edges)} edges "
            f"({len(matched_nodes)}/{len(self.nodes)} vertices matched)"
        )
        self.redraw_canvas()

    def Max_Clique(self):
        self._set_mode(None)
        G = self.build_nx_graph()
        clique = find_maximum_clique(G)

        for node in self.nodes:
            node["color"] = (
                COLOR_HIGHLIGHT_NODE if node["id"] in clique else COLOR_EXPOSED_NODE
            )
        for edge in self.edges_data:
            in_clique = edge["u"] in clique and edge["v"] in clique
            edge["color"] = COLOR_HIGHLIGHT_EDGE if in_clique else COLOR_NEUTRAL_EDGE

        self.statusbar.showMessage(f"Maximum Clique: {len(clique)} vertices")
        self.redraw_canvas()

    def Max_Independent_Set(self):
        self._set_mode(None)
        G = self.build_nx_graph()
        indep_set = find_maximum_independent_set(G)

        for node in self.nodes:
            node["color"] = (
                COLOR_HIGHLIGHT_NODE if node["id"] in indep_set else COLOR_NEUTRAL_NODE
            )
        for edge in self.edges_data:
            edge["color"] = COLOR_NEUTRAL_EDGE

        self.statusbar.showMessage(
            f"Maximum Independent Set: {len(indep_set)} vertices"
        )
        self.redraw_canvas()

    def Max_Vertex_Cover(self):
        self._set_mode(None)
        G = self.build_nx_graph()
        vertex_cover = find_minimum_vertex_cover(G)

        for node in self.nodes:
            node["color"] = (
                COLOR_HIGHLIGHT_NODE
                if node["id"] in vertex_cover
                else COLOR_NEUTRAL_NODE
            )
        for edge in self.edges_data:
            edge["color"] = COLOR_NEUTRAL_EDGE

        self.statusbar.showMessage(
            f"Minimum Vertex Cover: {len(vertex_cover)} vertices"
        )
        self.redraw_canvas()

    # ------------------------------------------------------------------
    # File Operations
    # ------------------------------------------------------------------

    def blankscreen(self):
        self._set_mode(None, "New graph created")
        self.nodes = []
        self.edges_data = []
        self._next_node_id = 0
        self.pencolor = DEFAULT_COLOR
        self.pencolorchange = DEFAULT_COLOR
        self.redraw_canvas()

    def savegraph(self):
        self._set_mode(None)
        self.folder = os.getcwd()
        file_name, _ = QFileDialog.getSaveFileName(
            self,
            "Save Design",
            os.path.join(self.folder, "untitled.txt"),
            "Text Files (*.txt);;All Files (*)",
        )
        if not file_name:
            return

        try:
            content = serialize_graph(self.nodes, self.edges_data)
            with open(file_name, "w", encoding="utf-8") as out_file:
                out_file.write(content)
        except OSError as exc:
            QMessageBox.warning(
                self,
                "Unable to save file",
                f'Could not save "{file_name}": {exc}',
            )
            return

        self.statusbar.showMessage(f"Saved graph to {file_name}")

    def opengraph(self):
        self._set_mode(None)
        self.folder = os.getcwd()
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            self.folder,
            "Text Files (*.txt);;All Files (*)",
            options=options,
        )
        if not filename:
            return

        try:
            with open(filename, "r", encoding="utf-8") as in_file:
                contents = in_file.read()
            nodes, edges = deserialize_graph(
                contents,
                default_node_color=DEFAULT_COLOR,
                default_edge_color=DEFAULT_COLOR,
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Unable to open file",
                f'Could not load graph from "{filename}": {exc}',
            )
            return

        self.nodes = nodes
        self.edges_data = edges
        self._next_node_id = (max((n["id"] for n in nodes), default=-1) + 1)
        self.redraw_canvas()
        self.statusbar.showMessage(
            f"Loaded {len(self.nodes)} nodes and {len(self.edges_data)} edges from {filename}"
        )

    # ------------------------------------------------------------------
    # UI Initialization, Events, & Rendering
    # ------------------------------------------------------------------

    def initUI(self):
        self.setMouseTracking(True)
        self.show()
        self.redraw_canvas()
        self.statusbar.showMessage("Ready — choose a tool to draw or edit a graph")

    def _canvas_pos(self, ev: QtGui.QMouseEvent) -> Optional[Tuple[int, int]]:
        """Map a main-window mouse event into ``self.label`` contents coordinates."""
        pt = self.label.mapFrom(self, ev.pos())
        contents = self.label.contentsRect()
        if not contents.contains(pt):
            return None
        return (pt.x() - contents.left(), pt.y() - contents.top())

    def mousePressEvent(self, ev: QtGui.QMouseEvent):
        if ev.button() != Qt.LeftButton:
            return
        pos = self._canvas_pos(ev)
        self._press_pos = pos
        self._moving_node_id = None
        if pos is not None and self.mode == "move_node":
            self._moving_node_id = find_node_at(
                self.nodes, pos[0], pos[1], radius=NODE_HIT_RADIUS
            )

    def mouseReleaseEvent(self, ev: QtGui.QMouseEvent):
        if ev.button() != Qt.LeftButton or self._press_pos is None:
            return

        press_pos = self._press_pos
        moving_id = self._moving_node_id
        self._press_pos = None
        self._moving_node_id = None

        rel_pos = self._canvas_pos(ev)
        if rel_pos is None:
            return

        x1, y1 = press_pos
        x2, y2 = rel_pos
        drag_dist = math.hypot(x2 - x1, y2 - y1)

        if self.mode == "add_node":
            if drag_dist <= CLICK_MOVE_TOLERANCE:
                if find_node_at(self.nodes, x2, y2, radius=MIN_NODE_SPACING) is None:
                    self.nodes.append(
                        {
                            "id": self._next_node_id,
                            "x": x2,
                            "y": y2,
                            "color": self.pencolor,
                        }
                    )
                    self._next_node_id += 1
                    self.redraw_canvas()

        elif self.mode == "add_edge":
            if drag_dist > 0:
                u_id = find_node_at(self.nodes, x1, y1, radius=NODE_HIT_RADIUS)
                v_id = find_node_at(self.nodes, x2, y2, radius=NODE_HIT_RADIUS)
                if u_id is not None and v_id is not None and u_id != v_id:
                    exists = any(
                        (e["u"] == u_id and e["v"] == v_id)
                        or (e["u"] == v_id and e["v"] == u_id)
                        for e in self.edges_data
                    )
                    if not exists:
                        self.edges_data.append(
                            {"u": u_id, "v": v_id, "color": self.pencolor}
                        )
                        self.redraw_canvas()

        elif self.mode == "delete_node":
            if drag_dist <= CLICK_MOVE_TOLERANCE:
                node_id = find_node_at(self.nodes, x2, y2, radius=NODE_HIT_RADIUS)
                if node_id is not None:
                    self.nodes = [n for n in self.nodes if n["id"] != node_id]
                    self.edges_data = [
                        e
                        for e in self.edges_data
                        if e["u"] != node_id and e["v"] != node_id
                    ]
                    self.redraw_canvas()

        elif self.mode == "delete_edge":
            if drag_dist <= CLICK_MOVE_TOLERANCE:
                edge_idx = find_edge_at(
                    self._nodes_by_id(),
                    self.edges_data,
                    x2,
                    y2,
                    tolerance=EDGE_HIT_TOLERANCE,
                )
                if edge_idx is not None:
                    del self.edges_data[edge_idx]
                    self.redraw_canvas()

        elif self.mode == "move_node":
            if moving_id is not None and drag_dist > 0:
                other_nodes = [n for n in self.nodes if n["id"] != moving_id]
                if find_node_at(other_nodes, x2, y2, radius=MIN_NODE_SPACING) is None:
                    for node in self.nodes:
                        if node["id"] == moving_id:
                            node["x"] = x2
                            node["y"] = y2
                            break
                    self.redraw_canvas()

        elif self.mode == "change_node_color":
            if drag_dist <= CLICK_MOVE_TOLERANCE:
                node_id = find_node_at(self.nodes, x2, y2, radius=NODE_HIT_RADIUS)
                if node_id is not None:
                    for node in self.nodes:
                        if node["id"] == node_id:
                            node["color"] = self.pencolorchange
                            break
                    self.redraw_canvas()

        elif self.mode == "change_edge_color":
            if drag_dist <= CLICK_MOVE_TOLERANCE:
                edge_idx = find_edge_at(
                    self._nodes_by_id(),
                    self.edges_data,
                    x2,
                    y2,
                    tolerance=EDGE_HIT_TOLERANCE,
                )
                if edge_idx is not None:
                    self.edges_data[edge_idx]["color"] = self.pencolorchange
                    self.redraw_canvas()

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self.redraw_canvas()

    def redraw_canvas(self):
        """Render edges and nodes onto a clean white pixmap sized to ``self.label.contentsRect()``."""
        contents = self.label.contentsRect()
        width = max(contents.width(), 1)
        height = max(contents.height(), 1)
        canvas = QtGui.QPixmap(width, height)
        canvas.fill(Qt.white)

        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing, True)

        nodes_by_id = self._nodes_by_id()

        # Draw edges underneath nodes.
        for edge in self.edges_data:
            u = nodes_by_id.get(edge["u"])
            v = nodes_by_id.get(edge["v"])
            if u is None or v is None:
                continue
            pen = QPen(QColor(edge["color"]), 3, Qt.SolidLine, Qt.RoundCap)
            painter.setPen(pen)
            painter.drawLine(u["x"], u["y"], v["x"], v["y"])

        # Draw nodes on top with a thin dark border for visibility against white.
        border_pen = QPen(QColor(COLOR_NODE_BORDER), 1.5, Qt.SolidLine)
        for node in self.nodes:
            painter.setPen(border_pen)
            painter.setBrush(QBrush(QColor(node["color"]), Qt.SolidPattern))
            painter.drawEllipse(
                QtCore.QPoint(node["x"], node["y"]), NODE_RADIUS, NODE_RADIUS
            )

        painter.end()
        self.label.setPixmap(canvas)


if __name__ == "__main__":
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = MyWindow()
    sys.exit(app.exec_())
