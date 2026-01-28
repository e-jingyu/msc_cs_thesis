import numpy as np
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from community_detect import _get_network_indices


def test_get_network_indices_basic():
    """Test network indices selection with simple data."""
    matrix = np.array([[0.0, 0.8, 0.2], [0.8, 0.0, 0.5], [0.2, 0.5, 0.0]])
    words = ["target", "word1", "word2"]
    targets = {"target"}
    
    indices, selected = _get_network_indices(matrix, words, targets)
    
    assert "target" in selected
    assert len(indices) == len(selected)
    assert all(isinstance(i, (int, np.integer)) for i in indices)


def test_get_network_indices_no_targets():
    """Test network indices when no target words exist."""
    matrix = np.array([[0.0, 0.5], [0.5, 0.0]])
    words = ["other1", "other2"]
    targets = {"missing"}
    
    indices, selected = _get_network_indices(matrix, words, targets)
    
    assert len(indices) > 0  # Should still return some words
    assert len(indices) == len(selected)


def test_get_network_indices_target_inclusion():
    """Test that target words are always included in selection."""
    matrix = np.array([
        [0.0, 0.1, 0.05, 0.02],
        [0.1, 0.0, 0.9, 0.8], 
        [0.05, 0.9, 0.0, 0.7],
        [0.02, 0.8, 0.7, 0.0]
    ])
    words = ["weak_target", "strong1", "strong2", "strong3"]
    targets = {"weak_target"}  # Target has weak connections but should still be included
    
    indices, selected = _get_network_indices(matrix, words, targets)
    
    assert "weak_target" in selected
    assert len(selected) >= 1


def test_get_network_indices_empty_matrix():
    """Test behavior with minimal data."""
    matrix = np.array([[0.0]])
    words = ["single"]
    targets = {"single"}
    
    indices, selected = _get_network_indices(matrix, words, targets)
    
    assert "single" in selected
    assert len(indices) == 1
    assert indices[0] == 0


if __name__ == "__main__":
    pytest.main([__file__])