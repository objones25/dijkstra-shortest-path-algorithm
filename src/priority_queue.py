import numpy as np
from numpy.typing import NDArray


class PriorityQueue:
    def __init__(self, num_nodes: int) -> None:
        """Initialize min-heap for Dijkstra's algorithm.
        
        Args:
            num_nodes: Number of nodes in the graph (for position tracking).
        """
        self.heap: list[tuple[float, int]] = []  # [(distance, node_idx), ...]
        self.position: NDArray[np.int_] = np.full(num_nodes, -1)  # -1 means not in heap
        self.size: int = 0
    
    # =========================================================================
    # Public API
    # =========================================================================
    
    def insert(self, node: int, distance: float) -> None:
        """Add a node with its distance to the heap.
        
        Args:
            node: Node index.
            distance: Distance from source.
        """
        self.heap.append((distance, node))
        self.position[node] = self.size
        self.size += 1
        self._heapify_up(self.size - 1)
    
    def extract_min(self) -> tuple[float, int]:
        """Remove and return the node with minimum distance.
        
        Returns:
            Tuple of (distance, node_idx).
            
        Raises:
            IndexError: If heap is empty.
        """
        if self.size == 0:
            raise IndexError("Heap is empty.")
        if self.size == 1:
            min_node = self.heap.pop()
            self.position[min_node[1]] = -1
            self.size = 0
            return min_node
        min_node = self.heap[0]
        self._swap(0, self.size - 1)
        self.heap.pop()
        self.position[min_node[1]] = -1
        self.size -= 1
        self._heapify_down(0)
        return min_node
    
    def decrease_key(self, node: int, new_distance: float) -> None:
        """Update a node's distance to a smaller value.
        
        Args:
            node: Node index.
            new_distance: New (smaller) distance.
            
        Raises:
            ValueError: If node is not in heap or new_distance is not smaller.
        """
        if self.position[node] == -1:
            raise ValueError("Node is not in heap.")
        if new_distance >= self.heap[self.position[node]][0]:
            raise ValueError("New distance must be strictly smaller than current distance.")
        self.heap[self.position[node]] = (new_distance, node)
        self._heapify_up(self.position[node])
    
    def is_empty(self) -> bool:
        """Check if the heap is empty.
        
        Returns:
            True if heap is empty, False otherwise.
        """
        return self.size == 0
    
    # =========================================================================
    # Helper methods - Heap structure
    # =========================================================================
    
    def _parent(self, index: int) -> int:
        """Return the parent index of the given index."""
        return (index - 1) // 2
    
    def _left_child(self, index: int) -> int:
        """Return the left child index of the given index."""
        return 2 * index + 1
    
    def _right_child(self, index: int) -> int:
        """Return the right child index of the given index."""
        return 2 * index + 2
    
    # =========================================================================
    # Helper methods - Heap property maintenance
    # =========================================================================
    
    def _swap(self, i: int, j: int) -> None:
        """Swap two elements in the heap and update position tracking.
        
        Args:
            i: First heap index.
            j: Second heap index.
        """
        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]
        self.position[self.heap[i][1]] = i
        self.position[self.heap[j][1]] = j
    
    def _heapify_up(self, index: int) -> None:
        """Bubble element up to maintain min-heap property.
        
        Args:
            index: Starting index to heapify from.
        """
        if index == 0:
            return
        parent = self._parent(index)
        if self.heap[parent][0] > self.heap[index][0]:
            self._swap(parent, index)
            self._heapify_up(parent)
    
    def _heapify_down(self, index: int) -> None:
        """Bubble element down to maintain min-heap property.
        
        Args:
            index: Starting index to heapify from.
        """
        if index >= self.size:
            return
        left = self._left_child(index)
        right = self._right_child(index)
        smallest = index
        if left < self.size and self.heap[left][0] < self.heap[smallest][0]:
            smallest = left
        if right < self.size and self.heap[right][0] < self.heap[smallest][0]:
            smallest = right
        if smallest != index:
            self._swap(index, smallest)
            self._heapify_down(smallest)
    
    # =========================================================================
    # Validation (optional, useful for debugging)
    # =========================================================================
    
    def _is_valid_heap(self) -> bool:
        """Verify that the heap property holds for all nodes.
        
        Returns:
            True if heap is valid, False otherwise.
        """
        if self.size == 0:
            return True
        for i in range(self.size):
            left = self._left_child(i)
            right = self._right_child(i)
            if left < self.size and self.heap[left][0] < self.heap[i][0]:
                return False
            if right < self.size and self.heap[right][0] < self.heap[i][0]:
                return False
        return True
