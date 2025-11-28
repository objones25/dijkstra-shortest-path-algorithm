from .graph import Graph
from .priority_queue import PriorityQueue
from numpy.typing import NDArray
import numpy as np

class Dijkstra:
    def __init__(self, graph: Graph, source: int) -> None:
        """Initialize Dijkstra's algorithm.
        
        Args:
            graph: Graph object to run algorithm on.
            source: Starting node index.
            
        Raises:
            ValueError: If source node is invalid.
        """
        if source < 0 or source >= graph.get_num_nodes():
            raise ValueError(f"Invalid source node: {source}")
        
        self.graph = graph
        self.source = source
        self.num_nodes = graph.get_num_nodes()
        self.priority_queue = PriorityQueue(self.num_nodes)
        self.distances: NDArray[np.floating] = np.full(self.num_nodes, np.inf)
        self.predecessors: NDArray[np.int_] = np.full(self.num_nodes, -1)
        self.visited: NDArray[np.bool_] = np.zeros(self.num_nodes, dtype=bool)

    def run(self, target: int | None = None) -> NDArray[np.floating]:
        """Run Dijkstra's algorithm from the source node.

        Args:
            target: Optional target node for early termination. If provided,
                   the algorithm stops once the shortest path to target is found.

        Returns:
            Array of shortest distances from source to all nodes.

        Raises:
            ValueError: If target is provided but invalid.
        """
        # Validate target if provided
        if target is not None and (target < 0 or target >= self.num_nodes):
            raise ValueError(f"Invalid target node: {target}")

        # Initialize source
        self.distances[self.source] = 0.0
        self.priority_queue.insert(self.source, 0.0)

        while not self.priority_queue.is_empty():
            distance, node = self.priority_queue.extract_min()

            # Skip if already visited
            if self.visited[node]:
                continue

            self.visited[node] = True

            # Early termination: stop if we've found the shortest path to target
            if target is not None and node == target:
                break

            # Relax edges
            neighbors = self.graph.get_node_neighbors(node)
            if neighbors.size > 0:
                for neighbor_idx, weight in neighbors:
                    neighbor = int(neighbor_idx)

                    # Skip if already visited
                    if self.visited[neighbor]:
                        continue

                    new_distance = distance + weight

                    if new_distance < self.distances[neighbor]:
                        self.distances[neighbor] = new_distance
                        self.predecessors[neighbor] = node

                        # Insert or decrease key depending on whether neighbor is in queue
                        if self.priority_queue.position[neighbor] == -1:
                            self.priority_queue.insert(neighbor, new_distance)
                        else:
                            self.priority_queue.decrease_key(neighbor, new_distance)

        return self.distances
    
    def get_path(self, target: int) -> list[int] | None:
        """Reconstruct shortest path from source to target.
        
        Args:
            target: Target node index.
            
        Returns:
            List of node indices forming the path from source to target,
            or None if no path exists.
        """
        if target < 0 or target >= self.num_nodes:
            raise ValueError(f"Invalid target node: {target}")
        
        if self.distances[target] == np.inf:
            return None  # No path exists
        
        path: list[int] = []
        current = target
        
        while current != -1:
            path.append(current)
            current = int(self.predecessors[current])
        
        path.reverse()
        return path
    
    def get_distance(self, target: int) -> float:
        """Get shortest distance from source to target.

        Args:
            target: Target node index.

        Returns:
            Shortest distance, or inf if no path exists.
        """
        if target < 0 or target >= self.num_nodes:
            raise ValueError(f"Invalid target node: {target}")

        return float(self.distances[target])

    def has_path_to(self, target: int) -> bool:
        """Check if a path exists from source to target.

        Args:
            target: Target node index.

        Returns:
            True if a path exists, False otherwise.

        Raises:
            ValueError: If target is invalid.
        """
        if target < 0 or target >= self.num_nodes:
            raise ValueError(f"Invalid target node: {target}")

        return bool(np.isfinite(self.distances[target]))

    def get_path_with_distance(self, target: int) -> tuple[list[int] | None, float]:
        """Get both the shortest path and distance from source to target.

        This is more efficient than calling get_path() and get_distance()
        separately when you need both values.

        Args:
            target: Target node index.

        Returns:
            Tuple of (path, distance) where path is a list of node indices
            or None if no path exists, and distance is the shortest distance
            (inf if no path exists).

        Raises:
            ValueError: If target is invalid.
        """
        if target < 0 or target >= self.num_nodes:
            raise ValueError(f"Invalid target node: {target}")

        distance = float(self.distances[target])
        path = self.get_path(target)

        return (path, distance)

    def get_all_reachable_nodes(self) -> list[int]:
        """Get all nodes reachable from the source node.

        Returns:
            List of node indices that are reachable from source (have finite distance).
            The source node itself is always included.
        """
        reachable: list[int] = []
        for node in range(self.num_nodes):
            if np.isfinite(self.distances[node]):
                reachable.append(node)

        return reachable
