# Dijkstra's Shortest Path Algorithm

A high-performance, fully-tested implementation of Dijkstra's shortest path algorithm in Python with NumPy optimization.

## Features

- **Complete Implementation**: Graph data structure with full CRUD operations
- **Optimized Performance**: Custom min-heap priority queue for O(E log V) complexity
- **Enhanced API**: Convenience methods for common use cases
- **Early Termination**: Optional target parameter for single-path queries
- **Comprehensive Testing**: 165+ tests with 100% core functionality coverage
- **Type Safety**: Full type hints for better IDE support
- **Production Ready**: Handles graphs with thousands of nodes efficiently

## Installation

### Prerequisites

- Python 3.13+
- NumPy 2.3.5+
- pytest 9.0.1+ (for testing)

### Setup

```bash
# Clone the repository
git clone https://github.com/objones25/dijkstra-shortest-path-algorithm.git
cd dijkstra-shortest-path-algorithm

# Install dependencies using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np
from src.graph import Graph
from src.algorithm import Dijkstra

# Create a graph with 4 nodes
adjacency_list = [
    np.array([[1, 1.0], [2, 5.0]]),  # Node 0 → 1 (weight 1), 0 → 2 (weight 5)
    np.array([[2, 1.0]]),              # Node 1 → 2 (weight 1)
    np.array([[3, 2.0]]),              # Node 2 → 3 (weight 2)
    np.array([])                       # Node 3 (destination)
]

graph = Graph(adjacency_list)

# Run Dijkstra's algorithm from node 0
dijkstra = Dijkstra(graph, source=0)
distances = dijkstra.run()

# Get path to node 3
path = dijkstra.get_path(3)
print(f"Shortest path to node 3: {path}")  # [0, 1, 2, 3]
print(f"Distance: {distances[3]}")          # 4.0
```

## Core API

### Graph Class

The `Graph` class represents a directed weighted graph using adjacency lists.

#### Construction

```python
from src.graph import Graph
import numpy as np

# Each node's neighbors are stored as [neighbor_index, weight] pairs
adjacency_list = [
    np.array([[1, 2.0]]),  # Node 0 connects to node 1 with weight 2.0
    np.array([[2, 3.0]]),  # Node 1 connects to node 2 with weight 3.0
    np.array([])           # Node 2 has no outgoing edges
]

graph = Graph(adjacency_list)
```

#### Methods

| Method | Description |
|--------|-------------|
| `get_num_nodes()` | Returns the number of nodes |
| `get_node_neighbors(node_idx)` | Returns neighbors of a node |
| `add_node(neighbors)` | Adds a new node to the graph |
| `remove_node(node_idx)` | Removes a node and all incident edges |
| `add_edge(from_node, to_node, weight)` | Adds a directed edge |
| `remove_edge(from_node, to_node)` | Removes a directed edge |
| `has_edge(from_node, to_node)` | Checks if edge exists |
| `get_edge_weight(from_node, to_node)` | Returns edge weight or None |
| `is_fully_connected()` | Checks if graph is strongly connected |

### Dijkstra Class

The `Dijkstra` class computes shortest paths using Dijkstra's algorithm.

#### Basic Usage

```python
from src.algorithm import Dijkstra

# Initialize with graph and source node
dijkstra = Dijkstra(graph, source=0)

# Run the algorithm (computes all shortest paths)
distances = dijkstra.run()

# Get shortest path to a specific node
path = dijkstra.get_path(target=3)

# Get distance to a specific node
distance = dijkstra.get_distance(target=3)
```

#### Enhanced Methods

##### Early Termination

Stop computation once target is reached (performance optimization):

```python
dijkstra = Dijkstra(graph, source=0)
distances = dijkstra.run(target=5)  # Stops when node 5 is reached
```

**Performance Impact**: Up to 17x faster for targets close to source!

##### Path Existence Check

```python
if dijkstra.has_path_to(target=5):
    print("Path exists!")
else:
    print("Unreachable")
```

##### Combined Path and Distance

More efficient than separate calls:

```python
path, distance = dijkstra.get_path_with_distance(target=5)
if path:
    print(f"Path: {path}, Distance: {distance}")
```

##### Get All Reachable Nodes

```python
reachable = dijkstra.get_all_reachable_nodes()
print(f"Can reach {len(reachable)} nodes from source")
```

## Examples

### Example 1: Basic Pathfinding

```python
import numpy as np
from src.graph import Graph
from src.algorithm import Dijkstra

# Create a simple graph: 0 → 1 → 2
adjacency_list = [
    np.array([[1, 1.0]]),
    np.array([[2, 2.0]]),
    np.array([])
]

graph = Graph(adjacency_list)
dijkstra = Dijkstra(graph, source=0)
dijkstra.run()

# Get path and distance
path = dijkstra.get_path(2)
distance = dijkstra.get_distance(2)
print(f"Path: {path}")        # [0, 1, 2]
print(f"Distance: {distance}") # 3.0
```

### Example 2: City Navigation

```python
# Map: Home → School → Park → Store
locations = ["Home", "School", "Park", "Store"]

adjacency_list = [
    np.array([[1, 2.5], [2, 6.0]]),  # Home
    np.array([[2, 1.5], [3, 4.0]]),  # School
    np.array([[3, 2.0]]),             # Park
    np.array([])                      # Store
]

graph = Graph(adjacency_list)
dijkstra = Dijkstra(graph, source=0)
dijkstra.run()

# Find shortest route from Home to Store
target = 3
path, distance = dijkstra.get_path_with_distance(target)
route = " → ".join([locations[node] for node in path])
print(f"Route: {route}")
print(f"Distance: {distance} km")
```

### Example 3: Graph Connectivity

```python
# Check if all nodes are reachable
dijkstra = Dijkstra(graph, source=0)
dijkstra.run()

reachable = dijkstra.get_all_reachable_nodes()
if len(reachable) == graph.get_num_nodes():
    print("All nodes reachable!")
else:
    unreachable = set(range(graph.get_num_nodes())) - set(reachable)
    print(f"Unreachable nodes: {unreachable}")
```

## Running the Demos

### Main Demonstration

Run the comprehensive demonstration showing all features:

```bash
python main.py
```

This demonstrates:

- Basic shortest path finding
- Early termination optimization
- Path existence checking
- Combined path and distance queries
- Reachability analysis
- Real-world city navigation example
- Graph connectivity analysis

### Performance Testing

Run extensive performance tests with random graphs:

```bash
python performance_test.py
```

Tests include:

- Small, medium, and large graphs (10 to 5000 nodes)
- Dense vs sparse graph comparison
- Early termination effectiveness
- Multiple query optimization
- Performance scaling analysis

**Sample Results:**

- Handles 5000 nodes in ~27ms
- Early termination: 4-17x speedup for close targets
- Query reuse: 58.5x faster for multiple queries from same source

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_algorithm.py -v

# Run with coverage (requires pytest-cov: pip install pytest-cov)
pytest tests/ --cov=src
```

**Test Coverage:**

- 165 total tests
- 100% of core functionality covered
- Tests for edge cases, connectivity, performance, and integration

## Performance Characteristics

### Time Complexity

- **Algorithm**: O((V + E) log V) using binary heap
- **Space**: O(V) for distances and predecessors

### Optimization Features

- Early termination for single-target queries
- Efficient priority queue with O(1) position tracking
- Vectorized NumPy operations for graph validation
- Result reuse for multiple queries from same source

### Benchmark Results

Graph size vs execution time (sparse graphs, avg degree = 5):

| Nodes | Edges | Full Run | Early Term (50%) | Speedup |
|-------|-------|----------|------------------|---------|
| 100   | 500   | 0.6 ms   | 0.5 ms          | 1.2x    |
| 500   | 2,500 | 3.5 ms   | 2.1 ms          | 1.7x    |
| 1,000 | 5,000 | 4.8 ms   | 4.2 ms          | 1.2x    |
| 5,000 | 25,000| 27 ms    | 9 ms            | 3.0x    |

## Project Structure

```text
dijkstra_shortest_path_algorithm/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── graph.py             # Graph data structure
│   ├── priority_queue.py    # Min-heap priority queue
│   └── algorithm.py         # Dijkstra's algorithm
├── tests/
│   ├── test_graph.py        # Graph tests (92 tests)
│   ├── test_priority_queue.py # Priority queue tests (30 tests)
│   └── test_algorithm.py    # Algorithm tests (73 tests)
├── main.py                  # Feature demonstrations
├── performance_test.py      # Performance benchmarks
├── pyproject.toml           # Project configuration
├── requirements.txt         # Pip dependencies
├── uv.lock                  # uv dependency lock file
├── LICENSE                  # MIT License
└── README.md                # This file
```

## Implementation Details

### Graph Representation

Graphs are stored as adjacency lists using NumPy arrays:

- Each node has an array of [neighbor_index, edge_weight] pairs
- Supports directed graphs with non-negative weights
- Validates graph structure on construction
- Prevents duplicate edges and invalid indices

### Priority Queue

Custom min-heap implementation optimized for Dijkstra's algorithm:

- O(log n) insert and extract-min operations
- O(log n) decrease-key operation
- O(1) position tracking for efficient updates
- Maintains heap property automatically

### Algorithm

Standard Dijkstra implementation with enhancements:

- Tracks distances, predecessors, and visited flags
- Supports early termination for single-target queries
- Path reconstruction from predecessor array
- Handles disconnected graphs (unreachable nodes = infinity)

## Contributing

Contributions are welcome! Please ensure:

- All tests pass: `pytest tests/`
- Code follows existing style conventions
- New features include tests
- Documentation is updated

## License

MIT License - see [LICENSE](LICENSE) file for details

## Author

objones25

## Acknowledgments

Based on Dijkstra's shortest path algorithm (1956) by Edsger W. Dijkstra.
