"""
Demonstration of Dijkstra's Shortest Path Algorithm Implementation

This script demonstrates the usage of the Graph and Dijkstra classes,
including all the new enhancement methods.
"""

import numpy as np
from src.graph import Graph
from src.algorithm import Dijkstra


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def demo_basic_usage() -> None:
    """Demonstrate basic Dijkstra's algorithm usage."""
    print_section("1. Basic Usage - Simple Graph")

    # Create a simple graph: 0 -> 1 -> 2 -> 3
    #                         \-> 2 (direct, longer path)
    adj_list = [
        np.array([[1, 1.0], [2, 5.0]]),  # Node 0 connects to 1 (weight 1) and 2 (weight 5)
        np.array([[2, 1.0]]),              # Node 1 connects to 2 (weight 1)
        np.array([[3, 2.0]]),              # Node 2 connects to 3 (weight 2)
        np.array([])                       # Node 3 has no outgoing edges
    ]

    graph = Graph(adj_list)
    print(f"Created graph with {graph.get_num_nodes()} nodes")

    # Run Dijkstra's algorithm from node 0
    dijkstra = Dijkstra(graph, source=0)
    distances = dijkstra.run()

    print("\nShortest distances from source (node 0):")
    for node in range(graph.get_num_nodes()):
        dist = distances[node]
        path = dijkstra.get_path(node)
        if path:
            path_str = " -> ".join(map(str, path))
            print(f"  Node {node}: distance = {dist:.1f}, path = {path_str}")
        else:
            print(f"  Node {node}: UNREACHABLE")


def demo_early_termination() -> None:
    """Demonstrate early termination feature."""
    print_section("2. Early Termination - Find Path to Specific Target")

    # Create a larger graph
    adj_list = [
        np.array([[1, 1.0], [2, 2.0]]),
        np.array([[3, 1.0], [4, 5.0]]),
        np.array([[3, 1.0]]),
        np.array([[5, 1.0]]),
        np.array([[5, 1.0]]),
        np.array([[6, 1.0]]),
        np.array([])
    ]

    graph = Graph(adj_list)
    print(f"Created graph with {graph.get_num_nodes()} nodes")

    # Find shortest path to node 3 only (early termination)
    target = 3
    dijkstra = Dijkstra(graph, source=0)
    print(f"\nFinding shortest path from node 0 to node {target} (with early termination)...")
    distances = dijkstra.run(target=target)

    path = dijkstra.get_path(target)
    print(f"Shortest path to node {target}: {' -> '.join(map(str, path))}")
    print(f"Distance: {distances[target]:.1f}")

    # Show which nodes were visited (early termination saves computation)
    visited_nodes = [i for i in range(graph.get_num_nodes()) if dijkstra.visited[i]]
    print(f"Nodes visited: {visited_nodes}")
    print(f"Nodes NOT visited (due to early termination): {[i for i in range(graph.get_num_nodes()) if not dijkstra.visited[i]]}")


def demo_has_path_to() -> None:
    """Demonstrate has_path_to() method."""
    print_section("3. Check Path Existence - has_path_to()")

    # Create a graph with two disconnected components
    adj_list = [
        np.array([[1, 1.0]]),     # Component 1: nodes 0-2
        np.array([[2, 1.0]]),
        np.array([]),
        np.array([[4, 1.0]]),     # Component 2: nodes 3-4
        np.array([])
    ]

    graph = Graph(adj_list)
    dijkstra = Dijkstra(graph, source=0)
    dijkstra.run()

    print("Graph has two disconnected components: (0-1-2) and (3-4)")
    print("\nChecking path existence from node 0:")
    for target in range(graph.get_num_nodes()):
        has_path = dijkstra.has_path_to(target)
        status = "✓ REACHABLE" if has_path else "✗ UNREACHABLE"
        print(f"  Node {target}: {status}")


def demo_get_path_with_distance() -> None:
    """Demonstrate get_path_with_distance() method."""
    print_section("4. Get Path and Distance Together - get_path_with_distance()")

    # Create a graph with multiple paths
    adj_list = [
        np.array([[1, 2.0], [2, 4.0]]),
        np.array([[2, 1.0], [3, 7.0]]),
        np.array([[3, 3.0]]),
        np.array([])
    ]

    graph = Graph(adj_list)
    dijkstra = Dijkstra(graph, source=0)
    dijkstra.run()

    print("Efficiently get both path and distance in one call:")
    print("\nFrom node 0 to all other nodes:")
    for target in range(graph.get_num_nodes()):
        path, distance = dijkstra.get_path_with_distance(target)
        if path:
            path_str = " -> ".join(map(str, path))
            print(f"  Node {target}: {path_str} (distance: {distance:.1f})")
        else:
            print(f"  Node {target}: No path (distance: {distance})")


def demo_get_all_reachable_nodes() -> None:
    """Demonstrate get_all_reachable_nodes() method."""
    print_section("5. Find All Reachable Nodes - get_all_reachable_nodes()")

    # Create a graph with partial connectivity
    adj_list = [
        np.array([[1, 1.0]]),
        np.array([[2, 1.0], [3, 2.0]]),
        np.array([[4, 1.0]]),
        np.array([]),
        np.array([]),
        np.array([[6, 1.0]]),  # Isolated component: nodes 5-6
        np.array([])
    ]

    graph = Graph(adj_list)

    # Test from different sources
    for source in [0, 5]:
        dijkstra = Dijkstra(graph, source=source)
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        print(f"\nFrom node {source}:")
        print(f"  Reachable nodes: {reachable}")
        print(f"  Total reachable: {len(reachable)} out of {graph.get_num_nodes()} nodes")


def demo_real_world_city_map() -> None:
    """Demonstrate with a real-world-like city map example."""
    print_section("6. Real-World Example - City Navigation")

    # City map: Home, School, Park, Store, Gym
    locations = ["Home", "School", "Park", "Store", "Gym"]

    # Create adjacency list (distances in km)
    adj_list = [
        np.array([[1, 2.5], [2, 6.0]]),      # Home -> School (2.5km), Park (6.0km)
        np.array([[2, 1.5], [3, 4.0]]),      # School -> Park (1.5km), Store (4.0km)
        np.array([[3, 2.0], [4, 3.0]]),      # Park -> Store (2.0km), Gym (3.0km)
        np.array([[4, 1.0]]),                 # Store -> Gym (1.0km)
        np.array([])                          # Gym (destination)
    ]

    graph = Graph(adj_list)
    dijkstra = Dijkstra(graph, source=0)  # Start from Home
    dijkstra.run()

    print(f"Finding shortest routes from {locations[0]} to all locations:\n")

    for i in range(len(locations)):
        path = dijkstra.get_path(i)
        distance = dijkstra.get_distance(i)

        if path:
            route = " -> ".join([locations[node] for node in path])
            print(f"{locations[i]:8} : {distance:.1f} km via {route}")
        else:
            print(f"{locations[i]:8} : UNREACHABLE")

    # Demonstrate finding quickest route to a specific location
    print("\nQuick query: How far to the Store?")
    target = 3  # Store
    if dijkstra.has_path_to(target):
        path, dist = dijkstra.get_path_with_distance(target)
        route = " -> ".join([locations[node] for node in path])
        print(f"  Route: {route}")
        print(f"  Distance: {dist:.1f} km")


def demo_graph_connectivity() -> None:
    """Demonstrate connectivity checking."""
    print_section("7. Graph Connectivity Analysis")

    # Create a strongly connected graph (cycle)
    print("\nStrongly connected graph (0 -> 1 -> 2 -> 0):")
    adj_list_connected = [
        np.array([[1, 1.0]]),
        np.array([[2, 1.0]]),
        np.array([[0, 1.0]])
    ]
    graph_connected = Graph(adj_list_connected)
    print(f"  Is fully connected? {graph_connected.is_fully_connected()}")

    # Test reachability from each node
    for source in range(3):
        dijkstra = Dijkstra(graph_connected, source=source)
        dijkstra.run()
        reachable = dijkstra.get_all_reachable_nodes()
        print(f"  From node {source}, can reach: {reachable}")

    # Create a weakly connected graph (linear)
    print("\nWeakly connected graph (0 -> 1 -> 2):")
    adj_list_weak = [
        np.array([[1, 1.0]]),
        np.array([[2, 1.0]]),
        np.array([])
    ]
    graph_weak = Graph(adj_list_weak)
    print(f"  Is fully connected? {graph_weak.is_fully_connected()}")

    # Test reachability from different nodes
    for source in range(3):
        dijkstra = Dijkstra(graph_weak, source=source)
        dijkstra.run()
        reachable = dijkstra.get_all_reachable_nodes()
        print(f"  From node {source}, can reach: {reachable}")


def main() -> None:
    """Run all demonstrations."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "    Dijkstra's Shortest Path Algorithm - Demonstration".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "═" * 68 + "╝")

    try:
        demo_basic_usage()
        demo_early_termination()
        demo_has_path_to()
        demo_get_path_with_distance()
        demo_get_all_reachable_nodes()
        demo_real_world_city_map()
        demo_graph_connectivity()

        print_section("Demonstration Complete!")
        print("\nAll features demonstrated successfully!")
        print("- Basic shortest path finding")
        print("- Early termination for specific targets")
        print("- Path existence checking")
        print("- Combined path and distance queries")
        print("- Reachability analysis")
        print("- Real-world navigation example")
        print("- Graph connectivity analysis")
        print()

    except Exception as e:
        print(f"\n❌ Error during demonstration: {e}")
        raise


if __name__ == "__main__":
    main()
