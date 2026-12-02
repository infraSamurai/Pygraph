"""Headless PyQt5 GUI tests covering Issues #2, #3, #4, #5, and #6."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QColor

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import BackendFile  # noqa: E402
from BackendFile import (  # noqa: E402
    COLOR_HIGHLIGHT_EDGE,
    COLOR_HIGHLIGHT_NODE,
    MyWindow,
    resolve_ui_file,
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def window(qapp):
    win = MyWindow()
    qapp.processEvents()
    yield win
    win.close()


def _label_to_window_pos(win: MyWindow, x: int, y: int) -> QPoint:
    top_left = win.label.contentsRect().topLeft()
    return win.label.mapTo(win, QPoint(x + top_left.x(), y + top_left.y()))


def _click_canvas(win: MyWindow, x: int, y: int) -> None:
    pos = _label_to_window_pos(win, x, y)
    press = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    release = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease, pos, Qt.LeftButton, Qt.NoButton, Qt.NoModifier
    )
    win.mousePressEvent(press)
    win.mouseReleaseEvent(release)


def _drag_canvas(win: MyWindow, x1: int, y1: int, x2: int, y2: int) -> None:
    p1 = _label_to_window_pos(win, x1, y1)
    p2 = _label_to_window_pos(win, x2, y2)
    press = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress, p1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    release = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease, p2, Qt.LeftButton, Qt.NoButton, Qt.NoModifier
    )
    win.mousePressEvent(press)
    win.mouseReleaseEvent(release)


def test_ui_resolution_and_initial_canvas(window):
    """Issue #3 & #5: UI resolves reliably, canvas is explicitly white, labels match semantics."""
    assert os.path.isfile(resolve_ui_file())
    assert window.maxMatch.text() == "Maximum Matching"
    assert window.actionFind_Maximal_Matching.text() == "Find Maximum Matching"

    pix = window.label.pixmap()
    assert pix is not None
    contents = window.label.contentsRect()
    assert pix.width() == contents.width()
    assert pix.height() == contents.height()
    # Explicitly white-filled background, never uninitialized pixel memory
    img = pix.toImage()
    assert img.pixelColor(5, 5) == QColor(Qt.white)


def test_no_resize_feedback_loop_on_window_or_toolbar(window, qapp):
    """Ensure setPixmap() inside redraw_canvas()/resizeEvent() never expands window or toolbar."""
    window.resize(1200, 800)
    for _ in range(5):
        qapp.processEvents()

    initial_win_size = (window.width(), window.height())
    initial_label_size = (window.label.width(), window.label.height())
    initial_btn_size = (window.maxMatch.width(), window.maxMatch.height())

    for _ in range(25):
        window.redraw_canvas()
        qapp.processEvents()

    assert (window.width(), window.height()) == initial_win_size
    assert (window.label.width(), window.label.height()) == initial_label_size
    assert (window.maxMatch.width(), window.maxMatch.height()) == initial_btn_size


def test_add_nodes_edges_vertical_horizontal_and_no_selfloops(window):
    """Issue #4: Horizontal & vertical edges work; self-loops, duplicates, and overlaps blocked."""
    window.addnode()
    _click_canvas(window, 100, 100)
    _click_canvas(window, 300, 100)  # horizontal from node 0
    _click_canvas(window, 100, 300)  # vertical from node 0
    _click_canvas(window, 102, 101)  # overlapping existing node -> rejected
    assert len(window.nodes) == 3

    # Clicking outside canvas (at window top-left toolbar area) must not add a node
    out_press = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress, QPoint(5, 5), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    out_rel = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease, QPoint(5, 5), Qt.LeftButton, Qt.NoButton, Qt.NoModifier
    )
    window.mousePressEvent(out_press)
    window.mouseReleaseEvent(out_rel)
    assert len(window.nodes) == 3

    window.addedge()
    # Horizontal edge (y1 == y2)
    _drag_canvas(window, 100, 100, 300, 100)
    assert len(window.edges_data) == 1
    # Vertical edge (x1 == x2)
    _drag_canvas(window, 100, 100, 100, 300)
    assert len(window.edges_data) == 2
    # Duplicate reversed edge rejected
    _drag_canvas(window, 300, 100, 100, 100)
    assert len(window.edges_data) == 2
    # Self-loop drag within one node's hit radius rejected
    _drag_canvas(window, 98, 98, 103, 103)
    assert len(window.edges_data) == 2


def test_delete_recolor_vertical_edge_and_move_node(window, monkeypatch):
    """Issue #4 & #5: Vertical edge recolor/delete, node move, and Cancel in color dialog."""
    window.addnode()
    _click_canvas(window, 150, 100)
    _click_canvas(window, 150, 300)
    window.addedge()
    _drag_canvas(window, 150, 100, 150, 300)
    assert len(window.edges_data) == 1

    # Recolor vertical edge
    monkeypatch.setattr(
        BackendFile.QColorDialog, "getColor", staticmethod(lambda *a, **kw: QColor("#ff00aa"))
    )
    window.changeEdgeColor()
    _click_canvas(window, 150, 200)
    assert window.edges_data[0]["color"] == "#ff00aa"

    # Move top node and verify edge follows node ID cleanly
    window.movenode()
    _drag_canvas(window, 150, 100, 250, 120)
    assert window.nodes[0]["x"] == 250
    assert window.nodes[0]["y"] == 120
    assert window.edges_data[0]["u"] == window.nodes[0]["id"]

    # Delete the moved edge by clicking its new midpoint (200, 210)
    window.deleteedge()
    _click_canvas(window, 200, 210)
    assert len(window.edges_data) == 0

    # Set Pen Color: Cancel must NOT lock out future calls (Issue #5)
    monkeypatch.setattr(
        BackendFile.QColorDialog, "getColor", staticmethod(lambda *a, **kw: QColor())
    )
    orig_pen = window.pencolor
    window.showColorMenu()
    assert window.pencolor == orig_pen

    monkeypatch.setattr(
        BackendFile.QColorDialog, "getColor", staticmethod(lambda *a, **kw: QColor("#00aa55"))
    )
    window.showColorMenu()
    assert window.pencolor == "#00aa55"


def test_tools_on_empty_and_demo_graph(window):
    """Issue #1, #2, #5: Empty graph never crashes; tools reset mode and find exact optima."""
    # Empty graph checks
    window.addnode()
    window.Max_Vertex_Cover()
    assert window.mode is None
    window.Max_Independent_Set()
    window.Max_Clique()
    window.Maximum_Edge_Matching()

    # Load author's 9-node, 10-edge demo graph
    pts = [
        (100, 100), (150, 250), (350, 300), (380, 150),
        (240, 200), (540, 260), (480, 360), (520, 170), (650, 220),
    ]
    edges_idx = [
        (0, 4), (1, 4), (2, 4), (2, 3), (2, 5),
        (2, 6), (3, 4), (3, 5), (3, 7), (7, 8),
    ]
    window.nodes = [
        {"id": i, "x": x, "y": y, "color": "#1e293b"} for i, (x, y) in enumerate(pts)
    ]
    window._next_node_id = len(pts)
    window.edges_data = [
        {"u": u, "v": v, "color": "#1e293b"} for u, v in edges_idx
    ]

    window.Maximum_Edge_Matching()
    matched_edges = [e for e in window.edges_data if e["color"] == COLOR_HIGHLIGHT_EDGE]
    assert len(matched_edges) == 4

    window.Max_Clique()
    clique_nodes = [n for n in window.nodes if n["color"] == COLOR_HIGHLIGHT_NODE]
    assert len(clique_nodes) == 3

    window.Max_Independent_Set()
    mis_nodes = [n for n in window.nodes if n["color"] == COLOR_HIGHLIGHT_NODE]
    assert len(mis_nodes) == 5

    window.Max_Vertex_Cover()
    mvc_nodes = [n for n in window.nodes if n["color"] == COLOR_HIGHLIGHT_NODE]
    assert len(mvc_nodes) == 4


def test_save_and_open_graph_and_malformed_file(window, tmp_path, monkeypatch):
    """Issue #6: Save/open round-trip works and malformed files preserve existing graph."""
    window.addnode()
    _click_canvas(window, 120, 120)
    _click_canvas(window, 240, 120)
    window.addedge()
    _drag_canvas(window, 120, 120, 240, 120)

    out_path = tmp_path / "saved.txt"
    monkeypatch.setattr(
        BackendFile.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **kw: (str(out_path), "Text Files (*.txt)")),
    )
    window.savegraph()
    assert out_path.is_file()

    # Clear and reload
    window.blankscreen()
    assert len(window.nodes) == 0

    monkeypatch.setattr(
        BackendFile.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **kw: (str(out_path), "Text Files (*.txt)")),
    )
    window.opengraph()
    assert len(window.nodes) == 2
    assert len(window.edges_data) == 1

    # Attempt to open a malformed file -> warning shown and existing graph preserved
    bad_path = tmp_path / "bad.txt"
    bad_path.write_text("not,a,valid,node,line\n", encoding="utf-8")
    warnings = []
    monkeypatch.setattr(
        BackendFile.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **kw: (str(bad_path), "Text Files (*.txt)")),
    )
    monkeypatch.setattr(
        BackendFile.QMessageBox,
        "warning",
        staticmethod(lambda *a, **kw: warnings.append(a)),
    )
    window.opengraph()
    assert len(warnings) == 1
    assert len(window.nodes) == 2
    assert len(window.edges_data) == 1
