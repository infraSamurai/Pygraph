# Pygraph

An interactive desktop graph editor and exact solver for graph optimization problems built with Python, PyQt5, and NetworkX.

## Features
- **Interactive Graph Editing**: Add, move, delete, and color vertices and edges; save and load graphs (`.txt`).
- **Exact Graph Algorithms**:
  - **Maximum Matching** (Edmonds' Blossom algorithm)
  - **Maximum Clique** (exact Bron–Kerbosch)
  - **Maximum Independent Set** (exact via complement clique)
  - **Minimum Vertex Cover** (exact via Gallai's identity)

## Requirements
- Python >= 3.8
- PyQt5
- NetworkX

### Installing Dependencies
```bash
pip3 install PyQt5 networkx
```

## Running the Application

1. Clone the repository:
   ```bash
   git clone https://github.com/infraSamurai/Pygraph.git
   cd Pygraph
   ```

2. Run the application directly with Python (from either the repository root or `Backend/`):
   ```bash
   python3 Backend/BackendFile.py
   ```
   Or open and execute `Backend/BackendFile.ipynb` in Jupyter Notebook.

## Running Tests
```bash
pytest
```
