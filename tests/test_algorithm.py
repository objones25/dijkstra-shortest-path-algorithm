"""Tests for Dijkstra's shortest path algorithm implementation."""

import numpy as np
import pytest

from src.algorithm import Dijkstra
from src.graph import Graph


class TestDijkstraInitialization:
    """Tests for Dijkstra initialization."""
    
    def test_init_valid_source(self):
        """Test initialization with valid source node."""
        # Simple triangle graph: 0->1 (1.0), 0->2 (2.0), 1->2 (1.0)
        adj_list = [
            np.array([[1, 1.0], [2, 2.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        
        assert dijkstra.source == 0
        assert dijkstra.num_nodes == 3
        assert np.all(dijkstra.distances == np.inf)
        assert np.all(dijkstra.predecessors == -1)
        assert np.all(dijkstra.visited == False)
    
    def test_init_invalid_source_negative(self):
        """Test that negative source raises ValueError."""
        adj_list = [np.array([[1, 1.0]]), np.array([])]
        graph = Graph(adj_list)
        
        with pytest.raises(ValueError, match="Invalid source node"):
            Dijkstra(graph, -1)
    
    def test_init_invalid_source_too_large(self):
        """Test that source >= num_nodes raises ValueError."""
        adj_list = [np.array([[1, 1.0]]), np.array([])]
        graph = Graph(adj_list)
        
        with pytest.raises(ValueError, match="Invalid source node"):
            Dijkstra(graph, 5)
    
    def test_init_different_source_nodes(self):
        """Test initialization with different valid source nodes."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        
        # Test each node as source
        for source in range(3):
            dijkstra = Dijkstra(graph, source)
            assert dijkstra.source == source


class TestDijkstraRun:
    """Tests for running Dijkstra's algorithm."""
    
    def test_run_simple_linear_graph(self):
        """Test on simple linear graph: 0->1->2."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 2.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 3.0
    
    def test_run_triangle_graph(self):
        """Test on triangle graph with multiple paths."""
        # 0->1 (1.0), 0->2 (5.0), 1->2 (1.0)
        # Shortest path 0->2 should be via 1 (total: 2.0)
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0  # Via node 1, not direct
    
    def test_run_single_node(self):
        """Test on single node graph."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
    
    def test_run_one_way_path(self):
        """Test with one-way paths where some nodes are harder to reach."""
        # 0->1->2, but also 2->0 (creating connectivity but harder path back)
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([[0, 10.0]])  # Long way back to maintain connectivity
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0
    
    def test_run_with_cycle(self):
        """Test graph with cycle: 0->1->2->0."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([[0, 1.0]])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0
    
    def test_run_complex_graph(self):
        """Test on more complex graph with multiple paths."""
        # Graph with 5 nodes, multiple paths to verify shortest path selection
        adj_list = [
            np.array([[1, 2.0], [2, 4.0]]),  # 0
            np.array([[2, 1.0], [3, 7.0]]),  # 1
            np.array([[3, 3.0]]),             # 2
            np.array([[4, 1.0]]),             # 3
            np.array([])                      # 4
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 2.0
        assert distances[2] == 3.0  # Via node 1
        assert distances[3] == 6.0  # Via nodes 1->2
        assert distances[4] == 7.0  # Via nodes 1->2->3
    
    def test_run_with_zero_weight_edges(self):
        """Test graph with zero-weight edges."""
        adj_list = [
            np.array([[1, 0.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 0.0
        assert distances[2] == 1.0
    
    def test_run_predecessors_updated(self):
        """Test that predecessors are correctly updated."""
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        assert dijkstra.predecessors[0] == -1  # Source has no predecessor
        assert dijkstra.predecessors[1] == 0   # 1's predecessor is 0
        assert dijkstra.predecessors[2] == 1   # 2's predecessor is 1 (not 0)
    
    def test_run_visited_flags(self):
        """Test that all reachable nodes are marked as visited."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        assert np.all(dijkstra.visited == True)
    
    def test_run_from_different_sources(self):
        """Test running from different source nodes."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([[0, 1.0]])
        ]
        graph = Graph(adj_list)
        
        # Run from source 0
        dijkstra0 = Dijkstra(graph, 0)
        distances0 = dijkstra0.run()
        assert distances0[0] == 0.0
        assert distances0[1] == 1.0
        assert distances0[2] == 2.0
        
        # Run from source 1
        dijkstra1 = Dijkstra(graph, 1)
        distances1 = dijkstra1.run()
        assert distances1[0] == 2.0  # 1->2->0
        assert distances1[1] == 0.0
        assert distances1[2] == 1.0


class TestDijkstraGetPath:
    """Tests for path reconstruction."""
    
    def test_get_path_direct_edge(self):
        """Test path reconstruction for direct edge."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        path = dijkstra.get_path(1)
        assert path == [0, 1]
    
    def test_get_path_multi_hop(self):
        """Test path reconstruction for multi-hop path."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([[3, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        path = dijkstra.get_path(3)
        assert path == [0, 1, 2, 3]
    
    def test_get_path_to_self(self):
        """Test path to source node itself."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        path = dijkstra.get_path(0)
        assert path == [0]
    
    def test_get_path_long_route(self):
        """Test path reconstruction for a longer route."""
        # 0->1->2, 2->0 (for connectivity)
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([[0, 10.0]])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        path = dijkstra.get_path(2)
        assert path == [0, 1, 2]
    
    def test_get_path_invalid_target_negative(self):
        """Test that negative target raises ValueError."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.get_path(-1)
    
    def test_get_path_invalid_target_too_large(self):
        """Test that target >= num_nodes raises ValueError."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.get_path(5)
    
    def test_get_path_shortest_among_multiple(self):
        """Test that shortest path is returned when multiple paths exist."""
        # Direct: 0->2 (5.0), Via 1: 0->1->2 (2.0)
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        path = dijkstra.get_path(2)
        assert path == [0, 1, 2]  # Shortest path via node 1
    
    def test_get_path_before_run(self):
        """Test that get_path works correctly even if called before run (should return None)."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        # Don't call run()
        
        path = dijkstra.get_path(1)
        assert path is None  # Distance is still infinity


class TestDijkstraGetDistance:
    """Tests for get_distance method."""
    
    def test_get_distance_direct_edge(self):
        """Test distance for direct edge."""
        adj_list = [
            np.array([[1, 3.5]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        distance = dijkstra.get_distance(1)
        assert distance == 3.5
    
    def test_get_distance_multi_hop(self):
        """Test distance for multi-hop path."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 2.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        distance = dijkstra.get_distance(2)
        assert distance == 3.0
    
    def test_get_distance_to_self(self):
        """Test distance to source node itself."""
        adj_list = [np.array([[1, 1.0]]), np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        distance = dijkstra.get_distance(0)
        assert distance == 0.0
    
    def test_get_distance_long_path(self):
        """Test distance for a longer path."""
        # 0->1->2, 2->0 (for connectivity)
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 2.0]]),
            np.array([[0, 10.0]])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        distance = dijkstra.get_distance(2)
        assert distance == 3.0  # 0->1->2
    
    def test_get_distance_invalid_target_negative(self):
        """Test that negative target raises ValueError."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.get_distance(-1)
    
    def test_get_distance_invalid_target_too_large(self):
        """Test that target >= num_nodes raises ValueError."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.get_distance(5)
    
    def test_get_distance_all_nodes(self):
        """Test getting distances to all nodes."""
        adj_list = [
            np.array([[1, 1.0], [2, 4.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()
        
        assert dijkstra.get_distance(0) == 0.0
        assert dijkstra.get_distance(1) == 1.0
        assert dijkstra.get_distance(2) == 2.0


class TestDijkstraEdgeCases:
    """Tests for edge cases and special scenarios."""
    
    def test_large_graph(self):
        """Test on a larger graph."""
        # Create a chain: 0->1->2->...->9
        adj_list = []
        for i in range(10):
            if i < 9:
                adj_list.append(np.array([[i + 1, 1.0]]))
            else:
                adj_list.append(np.array([]))
        
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        # Verify distances
        for i in range(10):
            assert distances[i] == float(i)
        
        # Verify path to last node
        path = dijkstra.get_path(9)
        assert path == list(range(10))
    
    def test_complete_graph(self):
        """Test on complete graph where all nodes connect to all others."""
        # 3-node complete graph
        adj_list = [
            np.array([[1, 1.0], [2, 2.0]]),
            np.array([[0, 1.0], [2, 1.0]]),
            np.array([[0, 2.0], [1, 1.0]])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0  # Direct or via 1, both are 2.0
    
    def test_graph_with_varying_weights(self):
        """Test graph with diverse edge weights."""
        adj_list = [
            np.array([[1, 10.0], [2, 3.0]]),
            np.array([[3, 2.0]]),
            np.array([[1, 1.0], [3, 8.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 4.0   # Via node 2
        assert distances[2] == 3.0   # Direct
        assert distances[3] == 6.0   # Via nodes 2->1
    
    def test_multiple_runs_same_instance(self):
        """Test that running algorithm multiple times gives consistent results."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        
        distances1 = dijkstra.run()
        distances2 = dijkstra.run()
        
        assert np.array_equal(distances1, distances2)
    
    def test_bidirectional_edges(self):
        """Test graph with bidirectional edges (symmetric)."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[0, 1.0], [2, 1.0]]),
            np.array([[1, 1.0]])
        ]
        graph = Graph(adj_list)
        
        # From node 0
        dijkstra0 = Dijkstra(graph, 0)
        distances0 = dijkstra0.run()
        assert distances0[2] == 2.0
        
        # From node 2
        dijkstra2 = Dijkstra(graph, 2)
        distances2 = dijkstra2.run()
        assert distances2[0] == 2.0


class TestDijkstraConnectivity:
    """Tests for relationship between connectivity and Dijkstra results."""
    
    def test_connected_from_source_yields_finite_distances(self):
        """Test that if graph is connected from source, all distances are finite."""
        # Create a graph that's reachable from node 0
        adj_list = [
            np.array([[1, 1.0], [2, 2.0]]),
            np.array([[3, 1.0]]),
            np.array([[3, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        
        # Verify graph is connected from source 0
        assert graph._is_connected(0, graph.adjacency_list) is True
        
        # Run Dijkstra from source 0
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        # All distances should be finite
        assert np.all(np.isfinite(distances))
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0
        assert distances[3] == 2.0
    
    def test_not_connected_from_source_yields_infinite_distances(self):
        """Test that unreachable nodes have infinite distance."""
        # Create a graph where node 3 is not reachable from node 0
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([]),
            np.array([])  # Node 3 isolated
        ]
        graph = Graph(adj_list)
        
        # Verify graph is NOT fully connected from source 0
        assert graph._is_connected(0, graph.adjacency_list) is False
        
        # Run Dijkstra from source 0
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        # Nodes 0, 1, 2 should be finite, node 3 should be infinite
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0
        assert np.isinf(distances[3])
    
    def test_fully_connected_graph_all_sources_yield_finite_distances(self):
        """Test that in fully connected graph, all nodes are reachable from any source."""
        # Create a strongly connected graph: 0->1->2->0
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 2.0]]),
            np.array([[0, 3.0]])
        ]
        graph = Graph(adj_list)
        
        # Verify graph is fully connected
        assert graph.is_fully_connected() is True
        
        # Test from each possible source
        for source in range(3):
            dijkstra = Dijkstra(graph, source)
            distances = dijkstra.run()
            
            # All distances should be finite
            assert np.all(np.isfinite(distances)), f"Infinite distance found from source {source}"
            assert distances[source] == 0.0, f"Source distance not 0 for node {source}"
    
    def test_fully_connected_complex_graph_all_finite(self):
        """Test fully connected complex graph yields all finite distances."""
        # Complex strongly connected graph
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0], [3, 5.0]]),
            np.array([[0, 2.0]]),
            np.array([[2, 1.0]])
        ]
        graph = Graph(adj_list)
        
        # Verify graph is fully connected
        assert graph.is_fully_connected() is True
        
        # Run Dijkstra from each node
        for source in range(4):
            dijkstra = Dijkstra(graph, source)
            distances = dijkstra.run()
            
            # All distances should be finite
            assert np.all(np.isfinite(distances)), f"Found infinite distance from source {source}"
            
            # Verify we can get path to each node
            for target in range(4):
                path = dijkstra.get_path(target)
                assert path is not None, f"No path from {source} to {target} in fully connected graph"
                if source != target:
                    assert len(path) >= 2, f"Path too short from {source} to {target}"
                    assert path[0] == source and path[-1] == target
    
    def test_partially_connected_mixed_distances(self):
        """Test partially connected graph has mix of finite and infinite distances."""
        # Graph with two components: (0-1-2) and (3-4)
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[0, 1.0], [2, 1.0]]),
            np.array([[1, 1.0]]),
            np.array([[4, 1.0]]),
            np.array([[3, 1.0]])
        ]
        graph = Graph(adj_list)
        
        # Graph is not fully connected
        assert graph.is_fully_connected() is False
        
        # From source 0: nodes 0,1,2 reachable, 3,4 not
        dijkstra0 = Dijkstra(graph, 0)
        distances0 = dijkstra0.run()
        
        assert distances0[0] == 0.0
        assert np.isfinite(distances0[1])
        assert np.isfinite(distances0[2])
        assert np.isinf(distances0[3])
        assert np.isinf(distances0[4])
        
        # From source 3: nodes 3,4 reachable, 0,1,2 not
        dijkstra3 = Dijkstra(graph, 3)
        distances3 = dijkstra3.run()
        
        assert np.isinf(distances3[0])
        assert np.isinf(distances3[1])
        assert np.isinf(distances3[2])
        assert distances3[3] == 0.0
        assert np.isfinite(distances3[4])


class TestDijkstraHasPathTo:
    """Tests for has_path_to method."""

    def test_has_path_to_connected_nodes(self):
        """Test has_path_to returns True for connected nodes."""
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        assert dijkstra.has_path_to(0) is True  # Source to itself
        assert dijkstra.has_path_to(1) is True
        assert dijkstra.has_path_to(2) is True

    def test_has_path_to_disconnected_node(self):
        """Test has_path_to returns False for disconnected nodes."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([]),
            np.array([])  # Node 2 is isolated
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        assert dijkstra.has_path_to(0) is True
        assert dijkstra.has_path_to(1) is True
        assert dijkstra.has_path_to(2) is False  # Unreachable

    def test_has_path_to_before_run(self):
        """Test has_path_to before running algorithm."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        # Don't call run()

        # Before run(), all distances are infinity (source not yet initialized)
        assert dijkstra.has_path_to(0) is False  # Not computed yet
        assert dijkstra.has_path_to(1) is False  # Not computed yet

    def test_has_path_to_invalid_target_negative(self):
        """Test has_path_to raises ValueError for negative target."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.has_path_to(-1)

    def test_has_path_to_invalid_target_too_large(self):
        """Test has_path_to raises ValueError for target >= num_nodes."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.has_path_to(5)

    def test_has_path_to_partially_connected_graph(self):
        """Test has_path_to in partially connected graph."""
        # Two components: (0-1-2) and (3-4)
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([]),
            np.array([[4, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        assert dijkstra.has_path_to(0) is True
        assert dijkstra.has_path_to(1) is True
        assert dijkstra.has_path_to(2) is True
        assert dijkstra.has_path_to(3) is False
        assert dijkstra.has_path_to(4) is False


class TestDijkstraGetPathWithDistance:
    """Tests for get_path_with_distance method."""

    def test_get_path_with_distance_direct_edge(self):
        """Test get_path_with_distance for direct edge."""
        adj_list = [
            np.array([[1, 3.5]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        path, distance = dijkstra.get_path_with_distance(1)
        assert path == [0, 1]
        assert distance == 3.5

    def test_get_path_with_distance_multi_hop(self):
        """Test get_path_with_distance for multi-hop path."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 2.0]]),
            np.array([[3, 3.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        path, distance = dijkstra.get_path_with_distance(3)
        assert path == [0, 1, 2, 3]
        assert distance == 6.0

    def test_get_path_with_distance_to_self(self):
        """Test get_path_with_distance to source node."""
        adj_list = [np.array([[1, 1.0]]), np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        path, distance = dijkstra.get_path_with_distance(0)
        assert path == [0]
        assert distance == 0.0

    def test_get_path_with_distance_no_path(self):
        """Test get_path_with_distance when no path exists."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([]),
            np.array([])  # Node 2 is isolated
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        path, distance = dijkstra.get_path_with_distance(2)
        assert path is None
        assert distance == float('inf')

    def test_get_path_with_distance_shortest_among_multiple(self):
        """Test get_path_with_distance returns shortest path."""
        # Direct: 0->2 (5.0), Via 1: 0->1->2 (2.0)
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        path, distance = dijkstra.get_path_with_distance(2)
        assert path == [0, 1, 2]
        assert distance == 2.0

    def test_get_path_with_distance_invalid_target_negative(self):
        """Test get_path_with_distance raises ValueError for negative target."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.get_path_with_distance(-1)

    def test_get_path_with_distance_invalid_target_too_large(self):
        """Test get_path_with_distance raises ValueError for target >= num_nodes."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.get_path_with_distance(5)

    def test_get_path_with_distance_before_run(self):
        """Test get_path_with_distance before running algorithm."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        # Don't call run()

        path, distance = dijkstra.get_path_with_distance(1)
        assert path is None
        assert distance == float('inf')


class TestDijkstraGetAllReachableNodes:
    """Tests for get_all_reachable_nodes method."""

    def test_get_all_reachable_nodes_fully_connected(self):
        """Test get_all_reachable_nodes in fully connected graph."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([[0, 1.0]])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        assert reachable == [0, 1, 2]

    def test_get_all_reachable_nodes_partially_connected(self):
        """Test get_all_reachable_nodes in partially connected graph."""
        # Two components: (0-1-2) and (3-4)
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([]),
            np.array([[4, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        assert reachable == [0, 1, 2]
        assert 3 not in reachable
        assert 4 not in reachable

    def test_get_all_reachable_nodes_single_node(self):
        """Test get_all_reachable_nodes with single isolated node."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        assert reachable == [0]

    def test_get_all_reachable_nodes_star_topology(self):
        """Test get_all_reachable_nodes in star topology from center."""
        # Center node 0 connects to nodes 1, 2, 3, 4
        adj_list = [
            np.array([[1, 1.0], [2, 2.0], [3, 3.0], [4, 4.0]]),
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        assert reachable == [0, 1, 2, 3, 4]

    def test_get_all_reachable_nodes_star_topology_from_leaf(self):
        """Test get_all_reachable_nodes in star topology from leaf."""
        # Center node 0 connects to nodes 1, 2, 3, 4
        adj_list = [
            np.array([[1, 1.0], [2, 2.0], [3, 3.0], [4, 4.0]]),
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 1)  # Start from leaf
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        assert reachable == [1]  # Only itself is reachable

    def test_get_all_reachable_nodes_before_run(self):
        """Test get_all_reachable_nodes before running algorithm."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        # Don't call run()

        reachable = dijkstra.get_all_reachable_nodes()
        # Before run(), all distances are infinity (source not yet initialized)
        assert reachable == []

    def test_get_all_reachable_nodes_order(self):
        """Test get_all_reachable_nodes returns nodes in index order."""
        adj_list = [
            np.array([[3, 1.0]]),
            np.array([]),
            np.array([]),
            np.array([[1, 1.0], [2, 1.0]])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        dijkstra.run()

        reachable = dijkstra.get_all_reachable_nodes()
        assert reachable == [0, 1, 2, 3]  # In index order


class TestDijkstraRunWithEarlyTermination:
    """Tests for run method with early termination."""

    def test_run_with_target_early_termination(self):
        """Test run with target stops early."""
        # Create a graph where we can verify early termination
        adj_list = [
            np.array([[1, 1.0], [2, 2.0]]),
            np.array([[3, 1.0]]),
            np.array([[3, 1.0]]),
            np.array([[4, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run(target=3)

        # Should have found path to target
        assert distances[3] == 2.0  # Via node 1

        # Node 4 may not be visited due to early termination
        # But we can verify node 3 is visited
        assert dijkstra.visited[3] == True

    def test_run_with_target_direct_neighbor(self):
        """Test run with target that is direct neighbor of source."""
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run(target=1)

        assert distances[1] == 1.0
        assert dijkstra.visited[1] == True

    def test_run_with_target_is_source(self):
        """Test run with target that is the source itself."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run(target=0)

        assert distances[0] == 0.0
        assert dijkstra.visited[0] == True

    def test_run_with_target_unreachable(self):
        """Test run with target that is unreachable."""
        adj_list = [
            np.array([[1, 1.0]]),
            np.array([]),
            np.array([])  # Node 2 is isolated
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run(target=2)

        assert distances[2] == float('inf')
        assert dijkstra.visited[2] == False

    def test_run_with_target_invalid_negative(self):
        """Test run raises ValueError for negative target."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)

        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.run(target=-1)

    def test_run_with_target_invalid_too_large(self):
        """Test run raises ValueError for target >= num_nodes."""
        adj_list = [np.array([])]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)

        with pytest.raises(ValueError, match="Invalid target node"):
            dijkstra.run(target=5)

    def test_run_with_target_none_behaves_normally(self):
        """Test run with target=None behaves like original implementation."""
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run(target=None)

        # All nodes should be visited
        assert np.all(dijkstra.visited == True)
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0

    def test_run_without_target_behaves_normally(self):
        """Test run without target parameter behaves like original."""
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),
            np.array([[2, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()  # No target parameter

        # All nodes should be visited
        assert np.all(dijkstra.visited == True)
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0

    def test_run_with_target_complex_graph(self):
        """Test run with target on complex graph."""
        adj_list = [
            np.array([[1, 2.0], [2, 4.0]]),
            np.array([[2, 1.0], [3, 7.0]]),
            np.array([[3, 3.0]]),
            np.array([[4, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run(target=3)

        assert distances[3] == 6.0  # Via 1->2->3
        assert dijkstra.visited[3] == True


class TestDijkstraIntegration:
    """Integration tests with complex scenarios."""

    def test_real_world_scenario_city_map(self):
        """Test simulating a city map with locations and distances."""
        # Simulate: Home(0) -> School(1) -> Park(2) -> Store(3) -> Home(0)
        # With shortcuts and alternative routes
        adj_list = [
            np.array([[1, 2.0], [3, 10.0]]),  # Home to School or Store
            np.array([[2, 3.0], [3, 8.0]]),   # School to Park or Store
            np.array([[3, 1.0]]),              # Park to Store
            np.array([[0, 9.0]])               # Store back to Home
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        # Shortest paths from Home
        assert distances[0] == 0.0   # Home to Home
        assert distances[1] == 2.0   # Home to School
        assert distances[2] == 5.0   # Home to School to Park
        assert distances[3] == 6.0   # Home to School to Park to Store
        
        # Verify path to Store
        path = dijkstra.get_path(3)
        assert path == [0, 1, 2, 3]
    
    def test_weighted_social_network(self):
        """Test simulating a weighted social network."""
        # Connection strengths between people (lower = closer relationship)
        adj_list = [
            np.array([[1, 1.0], [2, 5.0]]),   # Person 0's connections
            np.array([[2, 1.0], [3, 6.0]]),   # Person 1's connections
            np.array([[3, 2.0]]),              # Person 2's connections
            np.array([])                       # Person 3's connections
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        # Shortest social distance from Person 0
        assert distances[3] == 4.0  # Via 1->2->3, not direct 1->3
        
        path = dijkstra.get_path(3)
        assert path == [0, 1, 2, 3]
    
    def test_pathological_case_all_same_weight(self):
        """Test when all edges have the same weight."""
        adj_list = [
            np.array([[1, 1.0], [2, 1.0]]),
            np.array([[3, 1.0]]),
            np.array([[3, 1.0]]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 1.0
        assert distances[3] == 2.0  # Can reach via 1 or 2
    
    def test_star_topology(self):
        """Test star topology where center connects to all others."""
        # Center node 0 connects to nodes 1, 2, 3, 4
        adj_list = [
            np.array([[1, 1.0], [2, 2.0], [3, 3.0], [4, 4.0]]),
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([])
        ]
        graph = Graph(adj_list)
        dijkstra = Dijkstra(graph, 0)
        distances = dijkstra.run()
        
        assert distances[0] == 0.0
        assert distances[1] == 1.0
        assert distances[2] == 2.0
        assert distances[3] == 3.0
        assert distances[4] == 4.0
        
        # All paths should be direct from center
        for i in range(1, 5):
            path = dijkstra.get_path(i)
            assert path == [0, i]
