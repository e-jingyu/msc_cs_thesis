import numpy as np
from scipy import sparse
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from resistance_distance import resistance_distance_matrix, _process_adjacency_matrix


def test_resistance_distance_two_nodes():
    """Test resistance distance for two connected nodes."""
    laplacian = sparse.csr_matrix([[1, -1], [-1, 1]])
    result = resistance_distance_matrix(laplacian, ['A', 'B'])
    
    assert result['A']['A'] == 0.0
    assert result['B']['B'] == 0.0
    assert result['A']['B'] > 0
    assert result['A']['B'] == result['B']['A']


def test_resistance_distance_empty_matrix():
    """Test handling of empty matrix."""
    laplacian = sparse.csr_matrix((0, 0))
    result = resistance_distance_matrix(laplacian, [])
    assert result == {}


def test_process_adjacency_basic():
    """Test adjacency matrix processing."""
    ppmi_matrix = np.array([
        [0, 2.5, 1.0],
        [2.3, 0, 3.1],
        [0.8, 3.2, 0]
    ])
    result = _process_adjacency_matrix(ppmi_matrix)
    
    assert result.shape == (3, 3)
    assert np.all(result >= 0)
    assert np.allclose(result, result.T)
    assert np.all(np.diag(result) == 0)


def test_end_to_end_calculation():
    """Test complete resistance distance calculation pipeline."""
    ppmi_matrix = np.array([
        [0, 3.0, 1.0],
        [2.8, 0, 2.5],
        [0.9, 2.3, 0]
    ])
    
    adjacency = _process_adjacency_matrix(ppmi_matrix)
    degrees = np.sum(adjacency, axis=1)
    laplacian = np.diag(degrees) - adjacency
    sparse_laplacian = sparse.csr_matrix(laplacian)
    
    nodes = ['word1', 'word2', 'word3']
    result = resistance_distance_matrix(sparse_laplacian, nodes)
    
    assert len(result) == 3
    for node in nodes:
        assert result[node][node] == 0.0


if __name__ == "__main__":
    pytest.main([__file__])