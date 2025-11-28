"""Tests for the PriorityQueue min-heap implementation."""

import numpy as np
import pytest

from src.priority_queue import PriorityQueue


class TestPriorityQueueInitialization:
    """Tests for PriorityQueue initialization."""
    
    def test_init_empty_heap(self):
        """Test that a new priority queue is initialized correctly."""
        pq = PriorityQueue(5)
        assert pq.size == 0
        assert len(pq.heap) == 0
        assert pq.is_empty() is True
        assert np.all(pq.position == -1)
    
    def test_init_position_array_size(self):
        """Test that position array has correct size."""
        num_nodes = 10
        pq = PriorityQueue(num_nodes)
        assert len(pq.position) == num_nodes


class TestPriorityQueueInsert:
    """Tests for insert operation."""
    
    def test_insert_single_element(self):
        """Test inserting a single element."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        assert pq.size == 1
        assert pq.heap[0] == (10.0, 0)
        assert pq.position[0] == 0
        assert pq.is_empty() is False
    
    def test_insert_multiple_elements_ascending(self):
        """Test inserting elements in ascending order."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 20.0)
        pq.insert(2, 30.0)
        assert pq.size == 3
        assert pq.heap[0][0] == 10.0  # Min element at root
    
    def test_insert_multiple_elements_descending(self):
        """Test inserting elements in descending order."""
        pq = PriorityQueue(5)
        pq.insert(0, 30.0)
        pq.insert(1, 20.0)
        pq.insert(2, 10.0)
        assert pq.size == 3
        assert pq.heap[0][0] == 10.0  # Min element bubbles to root
        assert pq.heap[0][1] == 2
    
    def test_insert_maintains_heap_property(self):
        """Test that insert maintains min-heap property."""
        pq = PriorityQueue(10)
        values = [15.0, 10.0, 20.0, 8.0, 25.0, 5.0]
        for i, val in enumerate(values):
            pq.insert(i, val)
            assert pq._is_valid_heap()
    
    def test_insert_updates_position_tracking(self):
        """Test that position array is updated correctly."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 5.0)
        pq.insert(2, 15.0)
        
        # Verify position tracking
        for i in range(3):
            heap_idx = pq.position[i]
            assert heap_idx != -1
            assert pq.heap[heap_idx][1] == i


class TestPriorityQueueExtractMin:
    """Tests for extract_min operation."""
    
    def test_extract_min_empty_heap(self):
        """Test extracting from empty heap raises error."""
        pq = PriorityQueue(5)
        with pytest.raises(IndexError, match="Heap is empty"):
            pq.extract_min()
    
    def test_extract_min_single_element(self):
        """Test extracting the only element."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        distance, node = pq.extract_min()
        assert distance == 10.0
        assert node == 0
        assert pq.size == 0
        assert pq.is_empty() is True
        assert pq.position[0] == -1
    
    def test_extract_min_returns_minimum(self):
        """Test that extract_min returns the minimum element."""
        pq = PriorityQueue(5)
        pq.insert(0, 20.0)
        pq.insert(1, 10.0)
        pq.insert(2, 30.0)
        
        distance, node = pq.extract_min()
        assert distance == 10.0
        assert node == 1
        assert pq.size == 2
    
    def test_extract_min_maintains_heap_property(self):
        """Test that extract_min maintains heap property."""
        pq = PriorityQueue(10)
        values = [15.0, 10.0, 20.0, 8.0, 25.0, 5.0, 12.0]
        for i, val in enumerate(values):
            pq.insert(i, val)
        
        pq.extract_min()
        assert pq._is_valid_heap()
    
    def test_extract_min_sequence(self):
        """Test extracting all elements returns them in sorted order."""
        pq = PriorityQueue(7)
        values = [15.0, 10.0, 20.0, 8.0, 25.0, 5.0, 12.0]
        for i, val in enumerate(values):
            pq.insert(i, val)
        
        extracted = []
        while not pq.is_empty():
            distance, _ = pq.extract_min()
            extracted.append(distance)
        
        assert extracted == sorted(values)
    
    def test_extract_min_updates_position_tracking(self):
        """Test that position tracking is updated after extraction."""
        pq = PriorityQueue(5)
        pq.insert(0, 20.0)
        pq.insert(1, 10.0)
        pq.insert(2, 30.0)
        
        _, extracted_node = pq.extract_min()
        assert pq.position[extracted_node] == -1
        
        # Remaining nodes should have valid positions
        for i in range(5):
            if i != extracted_node:
                if pq.position[i] != -1:
                    heap_idx = pq.position[i]
                    assert pq.heap[heap_idx][1] == i


class TestPriorityQueueDecreaseKey:
    """Tests for decrease_key operation."""
    
    def test_decrease_key_node_not_in_heap(self):
        """Test decreasing key for node not in heap raises error."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        with pytest.raises(ValueError, match="Node is not in heap"):
            pq.decrease_key(1, 5.0)
    
    def test_decrease_key_larger_value(self):
        """Test that increasing distance raises error."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        with pytest.raises(ValueError, match="New distance must be strictly smaller"):
            pq.decrease_key(0, 20.0)
    
    def test_decrease_key_same_value(self):
        """Test that same value raises error."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        with pytest.raises(ValueError, match="New distance must be strictly smaller"):
            pq.decrease_key(0, 10.0)
    
    def test_decrease_key_single_element(self):
        """Test decreasing key of single element."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.decrease_key(0, 5.0)
        assert pq.heap[0] == (5.0, 0)
        assert pq.size == 1
    
    def test_decrease_key_bubbles_up(self):
        """Test that decrease_key properly bubbles element up."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 20.0)
        pq.insert(2, 30.0)
        
        # Node 2 should bubble to root
        pq.decrease_key(2, 5.0)
        assert pq.heap[0] == (5.0, 2)
    
    def test_decrease_key_maintains_heap_property(self):
        """Test that decrease_key maintains heap property."""
        pq = PriorityQueue(10)
        values = [15.0, 10.0, 20.0, 8.0, 25.0, 30.0, 12.0]
        for i, val in enumerate(values):
            pq.insert(i, val)
        
        pq.decrease_key(5, 3.0)
        assert pq._is_valid_heap()
        assert pq.heap[0][0] == 3.0
    
    def test_decrease_key_updates_position_tracking(self):
        """Test that position tracking is updated after decrease_key."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 20.0)
        pq.insert(2, 30.0)
        
        pq.decrease_key(2, 5.0)
        
        # Verify position tracking for all nodes
        for i in range(3):
            heap_idx = pq.position[i]
            assert pq.heap[heap_idx][1] == i


class TestPriorityQueueIsEmpty:
    """Tests for is_empty method."""
    
    def test_is_empty_new_heap(self):
        """Test that new heap is empty."""
        pq = PriorityQueue(5)
        assert pq.is_empty() is True
    
    def test_is_empty_after_insert(self):
        """Test that heap is not empty after insert."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        assert pq.is_empty() is False
    
    def test_is_empty_after_extract_all(self):
        """Test that heap is empty after extracting all elements."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 20.0)
        pq.extract_min()
        pq.extract_min()
        assert pq.is_empty() is True


class TestPriorityQueueHelperMethods:
    """Tests for helper methods."""
    
    def test_parent_index(self):
        """Test parent index calculation."""
        pq = PriorityQueue(5)
        assert pq._parent(1) == 0
        assert pq._parent(2) == 0
        assert pq._parent(3) == 1
        assert pq._parent(4) == 1
        assert pq._parent(5) == 2
        assert pq._parent(6) == 2
    
    def test_left_child_index(self):
        """Test left child index calculation."""
        pq = PriorityQueue(5)
        assert pq._left_child(0) == 1
        assert pq._left_child(1) == 3
        assert pq._left_child(2) == 5
    
    def test_right_child_index(self):
        """Test right child index calculation."""
        pq = PriorityQueue(5)
        assert pq._right_child(0) == 2
        assert pq._right_child(1) == 4
        assert pq._right_child(2) == 6
    
    def test_swap(self):
        """Test swap operation."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 20.0)
        
        # Swap elements
        pq._swap(0, 1)
        
        assert pq.heap[0] == (20.0, 1)
        assert pq.heap[1] == (10.0, 0)
        assert pq.position[0] == 1
        assert pq.position[1] == 0


class TestPriorityQueueHeapValidation:
    """Tests for heap validation."""
    
    def test_is_valid_heap_empty(self):
        """Test that empty heap is valid."""
        pq = PriorityQueue(5)
        assert pq._is_valid_heap() is True
    
    def test_is_valid_heap_single_element(self):
        """Test that single element heap is valid."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        assert pq._is_valid_heap() is True
    
    def test_is_valid_heap_after_operations(self):
        """Test heap validity after various operations."""
        pq = PriorityQueue(10)
        
        # Build heap
        for i in range(10):
            pq.insert(i, float(10 - i))
            assert pq._is_valid_heap()
        
        # Extract some elements (removes nodes 9, 8, 7 with distances 1, 2, 3)
        for _ in range(3):
            pq.extract_min()
            assert pq._is_valid_heap()
        
        # Decrease key for a node still in the heap (node 6 has distance 4)
        pq.decrease_key(6, 0.5)
        assert pq._is_valid_heap()


class TestPriorityQueueEdgeCases:
    """Tests for edge cases and stress scenarios."""
    
    def test_large_heap(self):
        """Test with a large number of elements."""
        num_nodes = 1000
        pq = PriorityQueue(num_nodes)
        
        # Insert elements in random order
        import random
        nodes = list(range(num_nodes))
        random.shuffle(nodes)
        
        for node in nodes:
            pq.insert(node, float(node))
        
        assert pq.size == num_nodes
        assert pq._is_valid_heap()
        
        # Extract all and verify order
        prev = -1.0
        while not pq.is_empty():
            distance, _ = pq.extract_min()
            assert distance >= prev
            prev = distance
    
    def test_duplicate_distances(self):
        """Test handling of duplicate distances."""
        pq = PriorityQueue(5)
        pq.insert(0, 10.0)
        pq.insert(1, 10.0)
        pq.insert(2, 10.0)
        
        assert pq.size == 3
        assert pq._is_valid_heap()
    
    def test_float_precision(self):
        """Test handling of float precision."""
        pq = PriorityQueue(5)
        pq.insert(0, 1.1)
        pq.insert(1, 1.2)
        pq.insert(2, 1.15)
        
        distance, _ = pq.extract_min()
        assert distance == 1.1
    
    def test_zero_and_negative_distances(self):
        """Test with zero and negative distances."""
        pq = PriorityQueue(5)
        pq.insert(0, 0.0)
        pq.insert(1, -5.0)
        pq.insert(2, 10.0)
        
        distance, node = pq.extract_min()
        assert distance == -5.0
        assert node == 1
    
    def test_infinity_distance(self):
        """Test with infinity distance."""
        pq = PriorityQueue(5)
        pq.insert(0, float('inf'))
        pq.insert(1, 10.0)
        
        distance, node = pq.extract_min()
        assert distance == 10.0
        assert node == 1
    
    def test_mixed_operations_sequence(self):
        """Test a realistic sequence of mixed operations."""
        pq = PriorityQueue(10)
        
        # Insert initial nodes
        pq.insert(0, 0.0)
        pq.insert(1, float('inf'))
        pq.insert(2, float('inf'))
        pq.insert(3, float('inf'))
        
        # Simulate Dijkstra-like updates
        pq.decrease_key(1, 5.0)
        pq.decrease_key(2, 3.0)
        
        distance, node = pq.extract_min()
        assert distance == 0.0
        assert node == 0
        
        distance, node = pq.extract_min()
        assert distance == 3.0
        assert node == 2
        
        pq.decrease_key(3, 2.0)
        
        distance, node = pq.extract_min()
        assert distance == 2.0
        assert node == 3
        
        assert pq._is_valid_heap()


class TestPriorityQueueIntegration:
    """Integration tests mimicking Dijkstra's algorithm usage."""
    
    def test_dijkstra_like_workflow(self):
        """Test a complete Dijkstra-like workflow."""
        num_nodes = 5
        pq = PriorityQueue(num_nodes)
        
        # Initialize: source at 0, others at infinity
        pq.insert(0, 0.0)
        for i in range(1, num_nodes):
            pq.insert(i, float('inf'))
        
        # Process nodes
        visited = []
        while not pq.is_empty():
            distance, node = pq.extract_min()
            visited.append(node)
            
            # Simulate relaxation of neighboring nodes
            if distance < float('inf'):
                for neighbor in range(num_nodes):
                    if pq.position[neighbor] != -1:  # Still in queue
                        new_dist = distance + 1.0
                        if new_dist < pq.heap[pq.position[neighbor]][0]:
                            pq.decrease_key(neighbor, new_dist)
        
        assert len(visited) == num_nodes
        assert visited[0] == 0  # Source processed first
