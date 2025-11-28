import numpy as np
from numpy.typing import NDArray

class Graph:
    def __init__(self, adjacency_list: list[NDArray[np.floating]]) -> None:
        if not self.is_valid_graph(adjacency_list): 
            raise ValueError("Invalid graph structure.")
        self.adjacency_list = adjacency_list

    def get_adjacency_list(self) -> list[NDArray[np.floating]]:
        return self.adjacency_list
    
    def get_num_nodes(self) -> int:
        return len(self.adjacency_list)
    
    def get_node_neighbors(self, node_idx: int) -> NDArray[np.floating]:
        return self.adjacency_list[node_idx]
    
    def add_node(self, neighbors: list[tuple[int, float]]) -> int:
        """Add a new node to the graph with specified neighbors.
        
        Args:
            neighbors: List of (neighbor_index, weight) tuples for the new node's edges.
                      Can be empty to add an isolated node.
        
        Returns:
            The index of the newly added node.
            
        Raises:
            ValueError: If neighbors contains invalid data or has duplicate edges.
        """
        if not neighbors:
            # Allow adding isolated nodes
            neighbor_array = np.array([], dtype=np.float64).reshape(0, 2)
            self.adjacency_list.append(neighbor_array)
            return len(self.adjacency_list) - 1
        
        new_node_idx = len(self.adjacency_list)
        n = new_node_idx  # Current number of nodes
        
        # Check for duplicate neighbor indices
        neighbor_indices = [idx for idx, _ in neighbors]
        if len(neighbor_indices) != len(set(neighbor_indices)):
            raise ValueError("Cannot add multiple edges to the same neighbor node.")
        
        # Validate all neighbor indices and weights
        for neighbor_idx, weight in neighbors:
            if neighbor_idx < 0 or neighbor_idx >= n:
                raise ValueError(f"Invalid neighbor index: {neighbor_idx}. Must be between 0 and {n-1}.")
            if weight < 0:
                raise ValueError(f"Edge weight must be non-negative, got {weight}.")
        
        # Create neighbor array for the new node
        neighbor_array = np.array(neighbors, dtype=np.float64)
        self.adjacency_list.append(neighbor_array)
        
        return new_node_idx
    
    def remove_node(self, node_idx: int) -> None:
        """Remove a node and all its incident edges from the graph.
        
        Args:
            node_idx: Index of the node to remove.
            
        Raises:
            ValueError: If node_idx is invalid.
        """
        n = len(self.adjacency_list)
        
        # Validate node index
        if node_idx < 0 or node_idx >= n:
            raise ValueError(f"Invalid node index: {node_idx}. Must be between 0 and {n-1}.")
        
        # Create a new adjacency list without the node
        temp_list: list[NDArray[np.floating]] = []
        for i in range(n):
            if i == node_idx:
                continue
            
            # Filter out edges pointing to the removed node and update indices
            neighbors = self.adjacency_list[i]
            if neighbors.size > 0:
                # Remove edges to node_idx
                mask = neighbors[:, 0] != node_idx
                filtered_neighbors = neighbors[mask].copy()
                
                # Update indices: decrement all indices > node_idx
                if filtered_neighbors.size > 0:
                    filtered_neighbors[:, 0] = np.where(
                        filtered_neighbors[:, 0] > node_idx,
                        filtered_neighbors[:, 0] - 1,
                        filtered_neighbors[:, 0]
                    )
                
                temp_list.append(filtered_neighbors)
            else:
                temp_list.append(neighbors)
        
        # Apply the changes
        self.adjacency_list = temp_list
    
    def add_edge(self, from_node: int, to_node: int, weight: float) -> None:
        """Add a directed edge from from_node to to_node with the given weight.
        
        Args:
            from_node: Source node index.
            to_node: Destination node index.
            weight: Edge weight (must be non-negative).
            
        Raises:
            ValueError: If node indices are invalid, weight is negative, or edge already exists.
        """
        n = len(self.adjacency_list)
        
        # Validate node indices
        if from_node < 0 or from_node >= n:
            raise ValueError(f"Invalid from_node index: {from_node}. Must be between 0 and {n-1}.")
        if to_node < 0 or to_node >= n:
            raise ValueError(f"Invalid to_node index: {to_node}. Must be between 0 and {n-1}.")
        
        # Validate weight
        if weight < 0:
            raise ValueError(f"Edge weight must be non-negative, got {weight}.")
        
        # Check if edge already exists
        if self.has_edge(from_node, to_node):
            raise ValueError(f"Edge from {from_node} to {to_node} already exists.")
        
        # Add the edge
        new_edge = np.array([[to_node, weight]], dtype=np.float64)
        neighbors = self.adjacency_list[from_node]
        
        if neighbors.size == 0:
            self.adjacency_list[from_node] = new_edge
        else:
            self.adjacency_list[from_node] = np.vstack([neighbors, new_edge])
    
    def remove_edge(self, from_node: int, to_node: int) -> None:
        """Remove the directed edge from from_node to to_node.
        
        Args:
            from_node: Source node index.
            to_node: Destination node index.
            
        Raises:
            ValueError: If edge doesn't exist.
        """
        n = len(self.adjacency_list)
        
        # Validate node indices
        if from_node < 0 or from_node >= n:
            raise ValueError(f"Invalid from_node index: {from_node}. Must be between 0 and {n-1}.")
        if to_node < 0 or to_node >= n:
            raise ValueError(f"Invalid to_node index: {to_node}. Must be between 0 and {n-1}.")
        
        # Check if edge exists
        if not self.has_edge(from_node, to_node):
            raise ValueError(f"Edge from {from_node} to {to_node} does not exist.")
        
        # Remove the edge
        neighbors = self.adjacency_list[from_node]
        mask = neighbors[:, 0] != to_node
        self.adjacency_list[from_node] = neighbors[mask]
    
    def has_edge(self, from_node: int, to_node: int) -> bool:
        """Check if there's a directed edge from from_node to to_node.
        
        Args:
            from_node: Source node index.
            to_node: Destination node index.
            
        Returns:
            True if the edge exists, False otherwise.
        """
        n = len(self.adjacency_list)
        
        if from_node < 0 or from_node >= n or to_node < 0 or to_node >= n:
            return False
        
        neighbors = self.adjacency_list[from_node]
        if neighbors.size == 0:
            return False
        
        return bool(np.any(neighbors[:, 0] == to_node))
    
    def get_edge_weight(self, from_node: int, to_node: int) -> float | None:
        """Returns the weight of the edge from from_node to to_node.
        
        Args:
            from_node: Source node index.
            to_node: Destination node index.
            
        Returns:
            The edge weight if the edge exists, None otherwise.
        """
        n = len(self.adjacency_list)
        
        if from_node < 0 or from_node >= n or to_node < 0 or to_node >= n:
            return None
        
        neighbors = self.adjacency_list[from_node]
        if neighbors.size == 0:
            return None
        
        mask = neighbors[:, 0] == to_node
        matching_edges = neighbors[mask]
        
        if matching_edges.size > 0:
            return float(matching_edges[0, 1])
        return None
    
    def is_valid_graph(self, adjacency_list: list[NDArray[np.floating]]) -> bool:
        """Validate graph structure and properties."""
        
        n = len(adjacency_list)
        if n == 0:
            return False
        
        # Validate all neighbors in one pass
        for node_idx in range(n):
            if not self._validate_neighbors(adjacency_list[node_idx], n):
                return False
        
        return True

    def _validate_neighbors(self, neighbors: NDArray[np.floating], n: int) -> bool:
        """Validate neighbors array structure and values using vectorized operations.
        
        Returns True if valid, False otherwise.
        """
        # Empty neighbor list is valid
        if neighbors.size == 0:
            return True
            
        # Check shape: must be Nx2 (each edge is [neighbor, weight])
        if neighbors.ndim != 2 or neighbors.shape[1] != 2:
            return False
        
        # Vectorized validation: check all neighbors and weights at once
        neighbor_indices = neighbors[:, 0].astype(int)
        weights = neighbors[:, 1]
        
        # Check for duplicate edges (multiple edges to the same neighbor)
        unique_neighbors = np.unique(neighbor_indices)
        if len(unique_neighbors) != len(neighbor_indices):
            return False  # Duplicate edges detected
        
        # All neighbor indices must be valid (0 to n-1) and all weights must be non-negative
        return bool(
            np.all((neighbor_indices >= 0) & (neighbor_indices < n)) and
            np.all(weights >= 0)
        )

    def _is_connected(self, src: int, adjacency_list: list[NDArray[np.floating]], confirmed_nodes: set[int] | None = None) -> bool:
        """Check if all nodes are reachable from src node using BFS.
        
        Args:
            src: Source node to start BFS from
            adjacency_list: Graph adjacency list
            confirmed_nodes: Optional set of nodes already confirmed to reach all nodes.
                           If we reach any of these during BFS, we can early exit.
        
        Returns:
            True if all nodes are reachable from src, False otherwise
        """
        n = len(adjacency_list)
        if n == 0:
            return True
        
        visited = np.zeros(n, dtype=bool)
        queue = [src]
        visited[src] = True
        
        while queue:
            node = queue.pop(0)
            neighbors: NDArray[np.floating] = adjacency_list[node]
            
            if neighbors.size > 0:
                for neighbor, _ in neighbors:
                    neighbor = int(neighbor)
                    
                    # Early exit optimization: if we reach a confirmed node, 
                    # src can reach all nodes
                    if confirmed_nodes and neighbor in confirmed_nodes:
                        return True
                    
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
        
        return bool(np.all(visited))
    
    def is_fully_connected(self) -> bool:
        """Check if graph is strongly connected (every node can reach every other node).
        
        A directed graph is strongly connected if there exists a directed path from 
        every node to every other node.
        
        Uses optimization: if during BFS from node A we reach node B that's already 
        confirmed to be able to reach all nodes, then A can also reach all nodes.
        
        Returns:
            True if the graph is strongly connected, False otherwise.
        
        Example:
            >>> # Strongly connected: 0->1->2->0
            >>> adj_list = [
            ...     np.array([[1, 1.0]]),
            ...     np.array([[2, 1.0]]),
            ...     np.array([[0, 1.0]])
            ... ]
            >>> graph = Graph(adj_list)
            >>> graph.is_fully_connected()
            True
            
            >>> # Not strongly connected: 0->1->2 (2 cannot reach 0 or 1)
            >>> adj_list = [
            ...     np.array([[1, 1.0]]),
            ...     np.array([[2, 1.0]]),
            ...     np.array([])
            ... ]
            >>> graph = Graph(adj_list)
            >>> graph.is_fully_connected()
            False
        """
        n = len(self.adjacency_list)
        if n <= 1:
            return True
        
        # Track nodes that are confirmed to reach all other nodes
        confirmed_nodes: set[int] = set()
        
        # Check if each node can reach all other nodes
        for node in range(n):
            if node in confirmed_nodes:
                # Already confirmed this node can reach all nodes
                continue
            
            # Check if this node can reach all nodes
            # Pass confirmed_nodes for early exit optimization
            if self._is_connected(node, self.adjacency_list, confirmed_nodes):
                confirmed_nodes.add(node)
            else:
                # If any node cannot reach all nodes, graph is not strongly connected
                return False
        
        return True
