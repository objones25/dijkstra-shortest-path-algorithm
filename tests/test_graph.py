import pytest
import numpy as np
from numpy.typing import NDArray
from src.graph import Graph


class TestGraphInitialization:
    """Tests for Graph initialization and validation."""
    
    def test_valid_simple_graph(self):
        """Test initialization with a simple valid graph."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.get_num_nodes() == 2
    
    def test_valid_complex_graph(self):
        """Test initialization with a more complex graph."""
        adjacency_list = [
            np.array([[1, 2.0], [2, 3.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.get_num_nodes() == 3
    
    def test_valid_graph_with_no_outgoing_edges(self):
        """Test that a node with no outgoing edges but incoming edges is valid."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([], dtype=np.float64).reshape(0, 2),  # Node 2 has no outgoing edges
        ]
        graph = Graph(adjacency_list)
        assert graph.get_num_nodes() == 3
        # Verify node 2 has no outgoing edges
        neighbors = graph.get_node_neighbors(2)
        assert neighbors.shape == (0, 2)
    
    def test_empty_graph_invalid(self):
        """Test that empty graph is invalid."""
        with pytest.raises(ValueError, match="Invalid graph structure"):
            Graph([])
    
    def test_disconnected_graph_valid(self):
        """Test that disconnected graphs are now allowed."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
            np.array([[3, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
        ]
        # Should not raise - disconnected graphs are allowed
        graph = Graph(adjacency_list)
        assert graph.get_num_nodes() == 4
    
    def test_negative_weight_invalid(self):
        """Test that negative weights are invalid."""
        adjacency_list = [
            np.array([[1, -1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        with pytest.raises(ValueError, match="Invalid graph structure"):
            Graph(adjacency_list)
    
    def test_invalid_neighbor_index(self):
        """Test that out-of-bounds neighbor indices are invalid."""
        adjacency_list = [
            np.array([[5, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        with pytest.raises(ValueError, match="Invalid graph structure"):
            Graph(adjacency_list)
    
    def test_invalid_neighbor_shape(self):
        """Test that incorrectly shaped neighbor arrays are invalid."""
        adjacency_list = [
            np.array([1.0, 2.0], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        with pytest.raises(ValueError, match="Invalid graph structure"):
            Graph(adjacency_list)


class TestGraphGetters:
    """Tests for Graph getter methods."""
    
    @pytest.fixture
    def sample_graph(self):
        """Create a sample graph for testing."""
        adjacency_list = [
            np.array([[1, 2.0], [2, 3.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        return Graph(adjacency_list)
    
    def test_get_adjacency_list(self, sample_graph):
        """Test getting the full adjacency list."""
        adj_list = sample_graph.get_adjacency_list()
        assert len(adj_list) == 3
        assert isinstance(adj_list, list)
    
    def test_get_num_nodes(self, sample_graph):
        """Test getting the number of nodes."""
        assert sample_graph.get_num_nodes() == 3
    
    def test_get_node_neighbors(self, sample_graph):
        """Test getting neighbors of a specific node."""
        neighbors = sample_graph.get_node_neighbors(0)
        assert neighbors.shape == (2, 2)
        assert neighbors[0, 0] == 1
        assert neighbors[0, 1] == 2.0
        assert neighbors[1, 0] == 2
        assert neighbors[1, 1] == 3.0
    


class TestAddNode:
    """Tests for adding nodes to the graph."""
    
    def test_add_node_basic(self):
        """Test adding a node to a simple graph with neighbors."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        # Add new node connected to node 0
        new_idx = graph.add_node([(0, 2.0)])
        assert new_idx == 2
        assert graph.get_num_nodes() == 3
        
        neighbors = graph.get_node_neighbors(2)
        assert neighbors.shape == (1, 2)
        assert neighbors[0, 0] == 0
        assert neighbors[0, 1] == 2.0
    
    def test_add_node_multiple_neighbors(self):
        """Test adding a node with multiple neighbors."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        # Add new node connected to both existing nodes
        new_idx = graph.add_node([(0, 2.0), (1, 3.0)])
        assert new_idx == 2
        assert graph.get_num_nodes() == 3
        
        neighbors = graph.get_node_neighbors(2)
        assert neighbors.shape == (2, 2)
    
    def test_add_multiple_nodes(self):
        """Test adding multiple nodes sequentially."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        idx1 = graph.add_node([(0, 1.0)])
        idx2 = graph.add_node([(1, 1.0)])
        idx3 = graph.add_node([(2, 1.0)])
        
        assert idx1 == 2
        assert idx2 == 3
        assert idx3 == 4
        assert graph.get_num_nodes() == 5
    
    def test_add_node_no_neighbors_creates_isolated_node(self):
        """Test that adding a node without neighbors creates an isolated node."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)

        # Should not raise - isolated nodes are allowed
        new_idx = graph.add_node([])
        assert new_idx == 2
        assert graph.get_num_nodes() == 3
        assert graph.get_node_neighbors(new_idx).size == 0
    
    def test_add_node_invalid_neighbor_index(self):
        """Test that adding a node with invalid neighbor index raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="Invalid neighbor index"):
            graph.add_node([(5, 1.0)])
    
    def test_add_node_negative_weight(self):
        """Test that adding a node with negative weight raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="must be non-negative"):
            graph.add_node([(0, -1.0)])


class TestRemoveNode:
    """Tests for removing nodes from the graph."""
    
    def test_remove_node_basic(self):
        """Test removing a node from a graph."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0], [1, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        graph.remove_node(1)
        assert graph.get_num_nodes() == 2
        
        # Node 0's neighbors should be updated: node 2 becomes node 1
        neighbors = graph.get_node_neighbors(0)
        assert neighbors.shape == (1, 2)
        assert neighbors[0, 0] == 1  # Was node 2, now node 1
        assert neighbors[0, 1] == 2.0
    
    def test_remove_node_updates_indices(self):
        """Test that removing a node correctly updates all indices."""
        # Create a properly connected graph where we can remove node 1
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0], [3, 3.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
            np.array([[3, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        graph.remove_node(1)
        assert graph.get_num_nodes() == 3
        
        # Node 0's edges: node 3 should become node 2
        neighbors = graph.get_node_neighbors(0)
        assert np.any(neighbors[:, 0] == 2)
    
    def test_remove_node_invalid_index(self):
        """Test removing a node with invalid index."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="Invalid node index"):
            graph.remove_node(5)
        
        with pytest.raises(ValueError, match="Invalid node index"):
            graph.remove_node(-1)
    
    def test_remove_node_disconnection_allowed(self):
        """Test that removing a node that disconnects the graph is now allowed."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)

        # Should not raise - disconnection is allowed
        graph.remove_node(1)
        assert graph.get_num_nodes() == 2


class TestAddEdge:
    """Tests for adding edges to the graph."""
    
    def test_add_edge_basic(self):
        """Test adding a new edge between two nodes."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0], [2, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        # Add a new edge
        graph.add_edge(0, 2, 5.0)
        neighbors = graph.get_node_neighbors(0)
        assert neighbors.shape == (2, 2)
        assert np.any((neighbors[:, 0] == 2) & (neighbors[:, 1] == 5.0))
    
    def test_add_edge_duplicate_raises_error(self):
        """Test that adding a duplicate edge raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="already exists"):
            graph.add_edge(0, 1, 2.0)
    
    def test_add_edge_negative_weight(self):
        """Test that adding an edge with negative weight raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="must be non-negative"):
            graph.add_edge(0, 1, -1.0)
    
    def test_add_edge_invalid_nodes(self):
        """Test that adding an edge with invalid node indices raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="Invalid from_node index"):
            graph.add_edge(5, 1, 1.0)
        
        with pytest.raises(ValueError, match="Invalid to_node index"):
            graph.add_edge(0, 5, 1.0)


class TestRemoveEdge:
    """Tests for removing edges from the graph."""
    
    def test_remove_edge_basic(self):
        """Test removing an edge from the graph."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0], [1, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        graph.remove_edge(0, 2)
        neighbors = graph.get_node_neighbors(0)
        assert neighbors.shape == (1, 2)
        assert neighbors[0, 0] == 1
        assert neighbors[0, 1] == 1.0
    
    def test_remove_edge_nonexistent(self):
        """Test removing a non-existent edge raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="does not exist"):
            graph.remove_edge(1, 1)
    
    def test_remove_edge_disconnection_allowed(self):
        """Test that removing an edge that disconnects the graph is now allowed."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)

        # Should not raise - disconnection is allowed
        graph.remove_edge(0, 1)
        assert not graph.has_edge(0, 1)
    
    def test_remove_edge_invalid_nodes(self):
        """Test that removing an edge with invalid node indices raises an error."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="Invalid from_node index"):
            graph.remove_edge(5, 1)
        
        with pytest.raises(ValueError, match="Invalid to_node index"):
            graph.remove_edge(0, 5)


class TestHasEdge:
    """Tests for checking edge existence."""
    
    def test_has_edge_exists(self):
        """Test checking if an edge exists."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.has_edge(0, 1) is True
        assert graph.has_edge(0, 2) is True
        assert graph.has_edge(1, 2) is True
        assert graph.has_edge(2, 0) is True
    
    def test_has_edge_not_exists(self):
        """Test checking if a non-existent edge exists."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.has_edge(1, 1) is False
        assert graph.has_edge(0, 0) is False
    
    def test_has_edge_invalid_indices(self):
        """Test checking edge with invalid indices returns False."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.has_edge(5, 1) is False
        assert graph.has_edge(0, 5) is False
        assert graph.has_edge(-1, 0) is False
    


class TestGetEdgeWeight:
    """Tests for getting edge weights."""
    
    def test_get_edge_weight_exists(self):
        """Test getting weight of an existing edge."""
        adjacency_list = [
            np.array([[1, 2.5], [2, 3.7]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.get_edge_weight(0, 1) == 2.5
        assert graph.get_edge_weight(0, 2) == 3.7
        assert graph.get_edge_weight(1, 2) == 1.5
        assert graph.get_edge_weight(2, 0) == 1.0
    
    def test_get_edge_weight_not_exists(self):
        """Test getting weight of a non-existent edge returns None."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.get_edge_weight(1, 1) is None
        assert graph.get_edge_weight(0, 0) is None
    
    def test_get_edge_weight_invalid_indices(self):
        """Test getting weight with invalid indices returns None."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.get_edge_weight(5, 1) is None
        assert graph.get_edge_weight(0, 5) is None
        assert graph.get_edge_weight(-1, 0) is None
    


class TestComplexOperations:
    """Tests for complex operations involving multiple methods."""
    
    def test_add_and_connect_new_node(self):
        """Test adding a node with initial connections."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        # Add new node with initial connection to node 1
        new_idx = graph.add_node([(1, 2.0)])
        
        # Add additional edge from node 0 to new node
        graph.add_edge(0, new_idx, 3.0)
        
        assert graph.has_edge(0, new_idx)
        assert graph.has_edge(new_idx, 1)
        assert graph.get_edge_weight(0, new_idx) == 3.0
        assert graph.get_edge_weight(new_idx, 1) == 2.0
    
    def test_remove_and_reconnect(self):
        """Test removing a node and reconnecting the graph."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0], [1, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        # This should work because graph remains connected
        graph.remove_node(1)
        assert graph.get_num_nodes() == 2
        
        # Node that was 2 is now 1
        assert graph.has_edge(0, 1)
        assert graph.has_edge(1, 0)
    
    def test_modify_weights_via_remove_add(self):
        """Test modifying edge weight by removing and re-adding."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 2.0]], dtype=np.float64),
            np.array([[2, 1.5]], dtype=np.float64),
            np.array([[0, 1.0], [1, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        original_weight = graph.get_edge_weight(0, 1)
        assert original_weight == 1.0
        
        graph.remove_edge(0, 1)
        graph.add_edge(0, 1, 5.0)
        
        new_weight = graph.get_edge_weight(0, 1)
        assert new_weight == 5.0
    
    def test_build_graph_incrementally(self):
        """Test building a graph incrementally."""
        # Start with minimal connected graph
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        # Add node 2 connected to node 0 (edge FROM n2 TO 0)
        n2 = graph.add_node([(0, 2.0)])
        # Add node 3 connected to node 2 (edge FROM n3 TO 2)
        n3 = graph.add_node([(2, 3.0)])
        
        # Add more connections
        graph.add_edge(0, n2, 3.0)  # Edge FROM 0 TO n2
        graph.add_edge(n3, 0, 4.0)  # Edge FROM n3 TO 0
        
        assert graph.get_num_nodes() == 4
        assert graph.has_edge(n2, 0)  # n2 -> 0
        assert graph.has_edge(0, n2)  # 0 -> n2
        assert graph.has_edge(n3, 2)  # n3 -> 2
        assert graph.has_edge(n3, 0)  # n3 -> 0


class TestConnectivity:
    """Tests for connectivity checking methods."""
    
    def test_is_fully_connected_simple_cycle(self):
        """Test strongly connected graph with simple cycle: 0->1->2->0."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_complete_graph(self):
        """Test fully connected graph where every node connects to every other."""
        adjacency_list = [
            np.array([[1, 1.0], [2, 1.0]], dtype=np.float64),
            np.array([[0, 1.0], [2, 1.0]], dtype=np.float64),
            np.array([[0, 1.0], [1, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_linear_not_connected(self):
        """Test linear graph (0->1->2) is not strongly connected."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
            np.array([], dtype=np.float64).reshape(0, 2),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is False
    
    def test_is_fully_connected_disconnected_components(self):
        """Test disconnected graph with two separate components."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
            np.array([[3, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is False
    
    def test_is_fully_connected_single_node(self):
        """Test single node graph is considered fully connected."""
        adjacency_list = [
            np.array([], dtype=np.float64).reshape(0, 2),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_two_nodes_bidirectional(self):
        """Test two nodes with bidirectional edges."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_two_nodes_unidirectional(self):
        """Test two nodes with only one direction is not strongly connected."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([], dtype=np.float64).reshape(0, 2),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is False
    
    def test_is_fully_connected_complex_strongly_connected(self):
        """Test complex strongly connected graph."""
        # Graph: 0->1->2, 1->3, 2->0, 3->2
        # All nodes can reach all others
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[2, 1.0], [3, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_with_isolated_node(self):
        """Test graph with isolated node is not strongly connected."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
            np.array([], dtype=np.float64).reshape(0, 2),
        ]
        graph = Graph(adjacency_list)
        assert graph.is_fully_connected() is False
    
    def test_is_fully_connected_early_exit_optimization(self):
        """Test that early exit optimization works correctly."""
        # Graph where later nodes reach earlier confirmed nodes
        # 0->1->2->3->0 (all strongly connected)
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[2, 1.0]], dtype=np.float64),
            np.array([[3, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        # The optimization should kick in as we verify each node
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_star_bidirectional(self):
        """Test star topology with bidirectional edges is strongly connected."""
        # Center node 0 connects to all, and all connect back
        # This means every node can reach every other node through center
        adjacency_list = [
            np.array([[1, 1.0], [2, 1.0], [3, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        # This IS strongly connected: e.g., 1->0->2, 2->0->3, etc.
        assert graph.is_fully_connected() is True
    
    def test_is_fully_connected_star_unidirectional(self):
        """Test star topology with only outgoing edges from center."""
        # Center node 0 can reach all, but nodes 1,2,3 cannot reach each other
        adjacency_list = [
            np.array([[1, 1.0], [2, 1.0], [3, 1.0]], dtype=np.float64),
            np.array([], dtype=np.float64).reshape(0, 2),
            np.array([], dtype=np.float64).reshape(0, 2),
            np.array([], dtype=np.float64).reshape(0, 2),
        ]
        graph = Graph(adjacency_list)
        # Not strongly connected: nodes 1,2,3 can't reach anything
        assert graph.is_fully_connected() is False


class TestEdgeCases:
    """Tests for edge cases and special scenarios."""
    
    def test_self_loop_allowed(self):
        """Test that self-loops are allowed if they don't break connectivity."""
        adjacency_list = [
            np.array([[0, 1.0], [1, 2.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.has_edge(0, 0)
        assert graph.get_edge_weight(0, 0) == 1.0
    
    def test_zero_weight_edge(self):
        """Test that zero-weight edges are valid."""
        adjacency_list = [
            np.array([[1, 0.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.get_edge_weight(0, 1) == 0.0
    
    def test_large_weight_values(self):
        """Test that large weight values are handled correctly."""
        adjacency_list = [
            np.array([[1, 1e10]], dtype=np.float64),
            np.array([[0, 1e10]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        assert graph.get_edge_weight(0, 1) == 1e10
    
    def test_many_parallel_edges_prevented(self):
        """Test that multiple edges between same nodes are prevented."""
        adjacency_list = [
            np.array([[1, 1.0]], dtype=np.float64),
            np.array([[0, 1.0]], dtype=np.float64),
        ]
        graph = Graph(adjacency_list)
        
        with pytest.raises(ValueError, match="already exists"):
            graph.add_edge(0, 1, 2.0)
